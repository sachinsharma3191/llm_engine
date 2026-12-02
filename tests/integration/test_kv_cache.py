"""Phase 2 acceptance: paged KV cache against the dense and no-cache oracles.

Runs on every available device (CPU always, MPS and CUDA when present) with a
seeded tiny Llama over a byte tokenizer, so it needs no network.
"""

import pytest
import torch
from transformers import DynamicCache

from custom_lllm_infereence_engine.engine.executor import (
    decode_step,
    forward_reference,
    prefill,
)
from custom_lllm_infereence_engine.engine.memory import (
    KVCacheManager,
    KVCacheSpec,
    OutOfBlocks,
    PagedModelRunner,
)
from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    RequestStatus,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

BLOCK = 4
TOL = 1e-4


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("kv_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture(params=available_devices())
def device(request):
    return torch.device(request.param)


@pytest.fixture
def model(device):
    return build_tiny_model(seed=0).to(device)


def make_manager(model, num_blocks=64, **kwargs) -> KVCacheManager:
    config = model.config
    spec = KVCacheSpec.from_model_config(
        config,
        compute_dtype=next(model.parameters()).dtype,
        block_size=BLOCK,
        storage_dtype=kwargs.pop("storage_dtype", None),
    )
    return KVCacheManager(
        spec,
        num_blocks,
        device=next(model.parameters()).device,
        model_key="tiny@rev0",
        **kwargs,
    )


def tokens(n: int, start: int = 3) -> list[int]:
    return [(start + i) % 250 for i in range(n)]


def reference_logits(model, ids: list[int]) -> torch.Tensor:
    device = next(model.parameters()).device
    tensor = torch.tensor([ids], device=device)
    return forward_reference(model, tensor, torch.ones_like(tensor))


def check(logits, expected, tol=TOL):
    assert torch.allclose(logits.float(), expected.float(), atol=tol)


class TestDenseVersusPagedVersusReference:

    @pytest.mark.parametrize(
        "length", [BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK, 3 * BLOCK + 2]
    )
    def test_per_step_logits_match_across_block_boundaries(self, model, length):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(length)
        paged = runner.prefill("s", prompt)
        check(paged, reference_logits(model, prompt))

        device = next(model.parameters()).device
        dense = prefill(
            model,
            torch.tensor([prompt], device=device),
            torch.ones(1, length, dtype=torch.long, device=device),
        )
        check(dense.logits, paged)

        sequence = list(prompt)
        cache = dense.cache
        for step in range(5):
            token = int(paged.argmax(-1))
            sequence.append(token)
            paged = runner.decode("s", token)
            mask = torch.ones(1, len(sequence), dtype=torch.long, device=device)
            dense_logits, cache = decode_step(
                model, torch.tensor([[token]], device=device), mask, cache
            )
            check(paged, dense_logits)
            check(paged, reference_logits(model, sequence))
        manager.check_invariants()

    def test_gather_round_trips_the_written_keys(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        runner.prefill("s", tokens(BLOCK + 2))
        keys, values = manager.gather("s")
        assert keys.shape[2] == BLOCK + 2
        assert torch.isfinite(keys).all() and torch.isfinite(values).all()


class TestPrefixReuse:

    def test_shared_prefix_hits_and_matches_a_cold_run(self, model):
        warm = make_manager(model)
        cold = make_manager(model, enable_prefix_cache=False)
        base = tokens(3 * BLOCK)
        extended = base + tokens(3, start=40)

        PagedModelRunner(model, warm).prefill("first", base)
        warm.release("first")
        hit_logits = PagedModelRunner(model, warm).prefill("second", extended)
        cold_logits = PagedModelRunner(model, cold).prefill("second", extended)

        assert warm.stats()["prefix_block_hits"] >= 2
        check(hit_logits, cold_logits)
        check(hit_logits, reference_logits(model, extended))
        warm.check_invariants()

    def test_a_different_model_revision_never_hits(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        runner.prefill("a", tokens(2 * BLOCK))
        manager.release("a")
        other = KVCacheManager(
            manager.spec, 64, device=manager.device, model_key="tiny@rev1"
        )
        assert other.open("b", tokens(2 * BLOCK + 1)) == 0

    def test_divergence_stops_reuse_at_the_last_identical_block(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        base = tokens(3 * BLOCK)
        runner.prefill("a", base)
        manager.release("a")
        diverged = base[: BLOCK + 1] + [99] + base[BLOCK + 2 :] + [1]
        assert manager.open("b", diverged) == BLOCK

    def test_prefix_reuse_never_leaves_zero_tokens_to_compute(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(2 * BLOCK)
        runner.prefill("a", prompt)
        manager.release("a")
        assert manager.open("b", prompt) == BLOCK


class TestCopyOnWriteAndFork:

    def test_forked_sequences_diverge_without_corrupting_each_other(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(BLOCK + 2)
        runner.prefill("parent", prompt)
        manager.fork("parent", "child")

        child_logits = runner.decode("child", 7)
        parent_logits = runner.decode("parent", 11)
        check(child_logits, reference_logits(model, prompt + [7]))
        check(parent_logits, reference_logits(model, prompt + [11]))
        # The full first block stays shared; the partial second block was copied on write.
        assert manager.table("parent").blocks[0] == manager.table("child").blocks[0]
        assert manager.table("parent").blocks[1] != manager.table("child").blocks[1]
        manager.check_invariants()

    def test_writing_into_a_shared_partial_block_copies_it(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        runner.prefill("parent", tokens(BLOCK + 1))
        shared = manager.table("parent").blocks[1]
        manager.fork("parent", "child")
        assert manager.allocator.refcount(shared) == 2
        runner.decode("child", 5)
        assert manager.table("child").blocks[1] != shared
        assert manager.allocator.refcount(shared) == 1
        manager.check_invariants()


class TestExhaustionEvictionAndRollback:

    def test_exhaustion_is_atomic(self, model):
        manager = make_manager(model, num_blocks=3)
        runner = PagedModelRunner(model, manager)
        runner.prefill("a", tokens(2 * BLOCK))
        manager.open("b", tokens(3 * BLOCK))
        before = manager.allocator.counts()
        with pytest.raises(OutOfBlocks):
            manager.prepare("b", 3 * BLOCK)
        assert manager.allocator.counts() == before
        # Only the two prefix blocks reused from "a" are present; the failed prepare added none.
        assert len(manager.table("b").blocks) == 2
        manager.release("b")
        manager.check_invariants()
        manager.release("a")
        assert manager.allocator.counts()["active"] == 0

    def test_unpinned_cached_blocks_are_evicted_under_pressure(self, model):
        manager = make_manager(model, num_blocks=4)
        runner = PagedModelRunner(model, manager)
        runner.prefill("a", tokens(2 * BLOCK))
        manager.release("a")
        assert manager.allocator.counts()["cached"] == 2
        runner.prefill("b", tokens(4 * BLOCK, start=100))
        assert manager.stats()["evictions"] == 2
        manager.check_invariants()

    def test_pinned_blocks_are_never_evicted(self, model):
        manager = make_manager(model, num_blocks=3)
        runner = PagedModelRunner(model, manager)
        runner.prefill("a", tokens(2 * BLOCK))
        pinned = list(manager.table("a").blocks)
        with pytest.raises(OutOfBlocks):
            runner.prefill("b", tokens(3 * BLOCK, start=100))
        assert manager.table("a").blocks == pinned
        assert manager.stats()["evictions"] == 0

    def test_offload_restores_an_evicted_prefix_with_identical_logits(self, model):
        manager = make_manager(model, num_blocks=3, offload=True)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(2 * BLOCK + 1)
        runner.prefill("a", prompt)
        manager.release("a")
        runner.prefill("evictor", tokens(2 * BLOCK, start=150))
        manager.release("evictor")
        assert manager.stats()["offloads"] >= 1
        restored = runner.prefill("again", prompt)
        assert manager.stats()["restores"] >= 1
        check(restored, reference_logits(model, prompt))

    def test_without_offload_an_evicted_prefix_is_a_miss(self, model):
        manager = make_manager(model, num_blocks=3)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(2 * BLOCK + 1)
        runner.prefill("a", prompt)
        manager.release("a")
        runner.prefill("evictor", tokens(2 * BLOCK, start=150))
        manager.release("evictor")
        assert manager.open("again", prompt) == 0
        assert manager.stats()["restores"] == 0

    def test_truncate_rolls_back_to_identical_logits(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        prompt = tokens(BLOCK + 1)
        runner.prefill("s", prompt)
        first = runner.decode("s", 9)
        runner.decode("s", 10)
        manager.truncate("s", len(prompt))
        again = runner.decode("s", 9)
        check(again, first)
        manager.check_invariants()

    def test_no_blocks_leak_after_many_sequences(self, model):
        manager = make_manager(model, num_blocks=8)
        runner = PagedModelRunner(model, manager)
        for index in range(12):
            name = f"s{index}"
            runner.prefill(name, tokens(BLOCK + index % 5, start=index))
            runner.decode(name, 4)
            manager.release(name)
            manager.check_invariants()
        assert manager.allocator.counts()["active"] == 0
        assert (
            manager.allocator.counts()["free"] + manager.allocator.counts()["cached"]
            == 8
        )


class TestReducedPrecisionAndStats:

    def test_reduced_precision_needs_explicit_opt_in(self, model):
        with pytest.raises(ValueError, match="allow_reduced_precision"):
            make_manager(model, storage_dtype=torch.float16)

    def test_reduced_precision_storage_stays_close_to_reference(self, model):
        if next(model.parameters()).dtype != torch.float32:
            pytest.skip("reduced-precision check assumes a float32 compute model")
        manager = make_manager(
            model,
            storage_dtype=torch.float16,
            allow_reduced_precision=True,
        )
        prompt = tokens(2 * BLOCK + 1)
        logits = PagedModelRunner(model, manager).prefill("s", prompt)
        assert manager.spec.bytes_per_token == manager.spec.bytes_per_token // 2 * 2
        check(logits, reference_logits(model, prompt), tol=5e-2)

    def test_stats_report_bytes_fragmentation_and_counters(self, model):
        manager = make_manager(model)
        runner = PagedModelRunner(model, manager)
        runner.prefill("s", tokens(BLOCK + 1))
        stats = manager.stats()
        assert stats["logical_bytes"] == (BLOCK + 1) * manager.spec.bytes_per_token
        assert stats["allocated_bytes"] == 2 * manager.spec.bytes_per_block
        assert 0.0 <= stats["fragmentation"] < 1.0
        assert stats["sequences"] == 1


class TestEngineIntegration:

    def request(self, prompt: str, rid: str) -> InferenceRequest:
        return InferenceRequest(
            prompt=prompt,
            request_id=rid,
            sampling_params=SamplingParams(temperature=0.0, max_new_tokens=6),
        )

    def test_paged_engine_matches_dense_engine_greedily(self, model, tokenizer):
        dense = GenerationEngine(model, tokenizer)
        paged = GenerationEngine(model, tokenizer, kv_cache=make_manager(model))
        prompt = "paged versus dense greedy check"
        expected = dense.generate(self.request(prompt, "d"))
        actual = paged.generate(self.request(prompt, "p"))
        assert actual.generated_token_ids == expected.generated_token_ids
        assert actual.status is RequestStatus.COMPLETED

    def test_second_request_reuses_the_first_requests_prompt_blocks(
        self, model, tokenizer
    ):
        manager = make_manager(model)
        engine = GenerationEngine(model, tokenizer, kv_cache=manager)
        prompt = "shared system prompt for both requests here"
        first = engine.generate(self.request(prompt, "one"))
        second = engine.generate(self.request(prompt, "two"))
        assert first.generated_token_ids == second.generated_token_ids
        assert manager.stats()["reused_tokens"] > 0
        assert manager.stats()["sequences"] == 0

    def test_cancellation_releases_every_block(self, model, tokenizer):
        manager = make_manager(model)
        engine = GenerationEngine(model, tokenizer, kv_cache=manager)
        calls = {"n": 0}

        def cancel_soon() -> bool:
            calls["n"] += 1
            return calls["n"] >= 3

        result = engine.generate(
            self.request("cancel me please", "c"), cancel_check=cancel_soon
        )
        assert result.status is RequestStatus.CANCELLED
        assert manager.stats()["sequences"] == 0
        assert manager.allocator.counts()["active"] == 0
        manager.check_invariants()
