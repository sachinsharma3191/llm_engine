"""Phase 4 acceptance: sharding contracts, Gloo tensor parallel, data-parallel workers.

Two ranks run as spawned CPU processes over Gloo. Worker fault tests use short
timeouts and check that the router reports the failing rank, returns the
healthy ones, and shuts down without hanging.
"""

import time

import pytest
import torch
from transformers import LlamaConfig

from custom_lllm_infereence_engine.distributed import (
    UnsupportedModeError,
    require_supported,
    support_matrix,
)
from custom_lllm_infereence_engine.distributed.data_parallel import shard_for
from custom_lllm_infereence_engine.distributed.tensor_parallel import (
    TensorParallelLlama,
    shard_slices,
    validate_tensor_parallel,
)
from custom_lllm_infereence_engine.distributed.tensor_parallel.runner import (
    run_tensor_parallel,
)
from custom_lllm_infereence_engine.distributed.workers.errors import (
    WorkerCrashed,
    WorkerError,
    WorkerTimeout,
    WorkerUnavailable,
)
from custom_lllm_infereence_engine.distributed.workers.router import DataParallelRouter
from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

SPEC = ("tests.fixtures.tiny_lm", "build_tiny_model", {"seed": 0})
IDS = [3, 17, 42, 99, 7, 120, 5, 64]
TOL = 1e-4


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    return str(write_byte_tokenizer(tmp_path_factory.mktemp("dist_tok")))


def request(rid: str, prompt: str, max_new: int = 5) -> InferenceRequest:
    return InferenceRequest(
        prompt=prompt,
        request_id=rid,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )


class TestShardingContracts:

    def test_routing_is_deterministic_and_in_range(self):
        ids = [f"req-{i}" for i in range(200)]
        first = [shard_for(rid, 3) for rid in ids]
        assert first == [shard_for(rid, 3) for rid in ids]
        assert set(first) == {0, 1, 2}
        assert all(shard_for(rid, 1) == 0 for rid in ids)

    def test_uneven_splits_are_rejected(self):
        with pytest.raises(ValueError):
            shard_slices(10, 3, 0)
        config = LlamaConfig(
            num_attention_heads=3,
            num_key_value_heads=3,
            hidden_size=12,
            intermediate_size=24,
        )
        with pytest.raises(ValueError, match="num_attention_heads"):
            validate_tensor_parallel(config, 2)

    def test_support_matrix_gates_unimplemented_modes(self):
        require_supported("data_parallel_cpu_gloo")
        with pytest.raises(UnsupportedModeError):
            require_supported("pipeline_parallel")
        with pytest.raises(UnsupportedModeError):
            require_supported("no_such_mode")
        assert any(entry.status == "pending-hardware" for entry in support_matrix())


class TestTensorParallelParity:

    @pytest.fixture(scope="class")
    def reference(self):
        model = build_tiny_model(seed=0).eval()
        with torch.inference_mode():
            return model(torch.tensor([IDS])).logits

    def test_single_rank_matches_the_full_model(self, reference):
        model = build_tiny_model(seed=0).eval()
        sharded = TensorParallelLlama(model, rank=0, world_size=1)
        with torch.inference_mode():
            logits = sharded.forward(torch.tensor([IDS]))
        assert torch.allclose(logits, reference, atol=TOL)

    def test_two_ranks_match_the_single_process_logits_and_ids(self, reference):
        logits = run_tensor_parallel(SPEC, IDS, world_size=2, timeout_seconds=60)
        assert torch.allclose(logits, reference, atol=TOL)
        assert torch.equal(logits.argmax(-1), reference.argmax(-1))

    def test_a_rank_failure_surfaces_without_hanging(self):
        started = time.monotonic()
        with pytest.raises(Exception):
            run_tensor_parallel(SPEC, IDS, world_size=2, fail_rank=1, timeout_seconds=5)
        assert time.monotonic() - started < 90


class TestDataParallelWorkers:

    @pytest.fixture(scope="class")
    def router(self, tokenizer_dir):
        with DataParallelRouter(
            SPEC, tokenizer_dir, world_size=2, timeout_seconds=60
        ) as pool:
            yield pool

    @pytest.fixture(scope="class")
    def local_engine(self, tokenizer_dir):
        model = build_tiny_model(seed=0).eval()
        tokenizer = TokenizerManager(
            TokenizerConfig(tokenizer_dir, local_files_only=True)
        )
        return GenerationEngine(model, tokenizer)

    def test_every_request_returns_once_and_matches_the_local_engine(
        self, router, local_engine
    ):
        prompts = {f"r{i}": f"prompt number {i}" for i in range(6)}
        requests = [request(rid, text) for rid, text in prompts.items()]
        outcome = router.generate(requests)
        assert outcome.failures == {} and outcome.duplicates == 0
        assert set(outcome.results) == set(prompts)
        for rid, text in prompts.items():
            expected = local_engine.generate(request(rid, text))
            assert outcome.results[rid]["generated_token_ids"] == list(
                expected.generated_token_ids
            )

    def test_a_duplicate_reply_is_counted_and_dropped(self, router):
        outcome = router.generate([request("dup", "same"), request("dup", "same")])
        assert set(outcome.results) == {"dup"}
        assert outcome.duplicates == 1

    def test_a_hung_worker_times_out_and_the_others_still_answer(self, tokenizer_dir):
        with DataParallelRouter(
            SPEC, tokenizer_dir, world_size=2, timeout_seconds=8
        ) as pool:
            hung_rank = 0
            healthy_rank = 1
            hung = next(
                f"h{i}" for i in range(100) if shard_for(f"h{i}", 2) == hung_rank
            )
            healthy = next(
                f"o{i}" for i in range(100) if shard_for(f"o{i}", 2) == healthy_rank
            )
            pool.inject_fault(hung_rank, "hang")
            outcome = pool.generate([request(hung, "stuck"), request(healthy, "fine")])
            assert healthy in outcome.results
            assert isinstance(outcome.failures[hung], WorkerTimeout)
            assert outcome.failures[hung].rank == hung_rank
            later = pool.generate([request(hung, "again")])
            assert isinstance(later.failures[hung], WorkerUnavailable)

    def test_a_crashed_worker_is_reported_by_rank(self, tokenizer_dir):
        with DataParallelRouter(
            SPEC, tokenizer_dir, world_size=2, timeout_seconds=30
        ) as pool:
            crashing = next(f"c{i}" for i in range(100) if shard_for(f"c{i}", 2) == 1)
            pool.inject_fault(1, "crash")
            outcome = pool.generate([request(crashing, "boom")])
            assert isinstance(outcome.failures[crashing], WorkerCrashed)
            assert outcome.failures[crashing].rank == 1

    def test_shutdown_joins_every_worker(self, tokenizer_dir):
        pool = DataParallelRouter(SPEC, tokenizer_dir, world_size=2, timeout_seconds=30)
        processes = list(pool._procs)
        pool.close()
        assert not any(proc.is_alive() for proc in processes)

    def test_worker_errors_are_typed(self):
        error = WorkerError(2, "boom")
        assert error.rank == 2 and "rank 2" in str(error)
