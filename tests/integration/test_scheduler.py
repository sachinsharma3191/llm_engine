"""Phase 3 acceptance: continuous batching against single-request references.

A seeded tiny model over a byte tokenizer keeps this offline. A fake clock
makes admission timing deterministic.
"""

import dataclasses

import pytest
import torch

from custom_lllm_infereence_engine.engine.executor import forward_reference
from custom_lllm_infereence_engine.engine.memory import (
    KVCacheManager,
    KVCacheSpec,
    PagedModelRunner,
)
from custom_lllm_infereence_engine.engine.runtime.engine import (
    FinishReason,
    GenerationEngine,
)
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    RequestStatus,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
    QueueFullError,
    run_batch,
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
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("sched_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture(params=available_devices())
def device(request):
    return torch.device(request.param)


@pytest.fixture
def model(device):
    return build_tiny_model(seed=0).to(device)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def make_kv(model, num_blocks=128, **kwargs) -> KVCacheManager:
    spec = KVCacheSpec.from_model_config(
        model.config,
        compute_dtype=next(model.parameters()).dtype,
        block_size=BLOCK,
    )
    return KVCacheManager(
        spec,
        num_blocks,
        device=next(model.parameters()).device,
        model_key="tiny@rev0",
        **kwargs,
    )


def make_scheduler(model, tokenizer, kv, **policy) -> ContinuousBatchingScheduler:
    return ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(**policy) if policy else None,
        clock=FakeClock(),
    )


def request(rid: str, prompt: str, max_new: int = 6, **sampling) -> InferenceRequest:
    params = SamplingParams(
        temperature=sampling.pop("temperature", 0.0), max_new_tokens=max_new, **sampling
    )
    return InferenceRequest(prompt=prompt, request_id=rid, sampling_params=params)


def reference_ids(model, tokenizer, prompt: str, max_new: int) -> tuple[int, ...]:
    engine = GenerationEngine(model, tokenizer)
    result = engine.generate(request("ref", prompt, max_new))
    return result.generated_token_ids


PROMPTS = [
    "a",
    "a longer prompt with more tokens in it",
    "short",
    "medium length text here",
]


class TestBatchedForward:

    def test_rows_at_different_lengths_match_their_own_references(
        self, model, tokenizer
    ):
        kv = make_kv(model)
        runner = PagedModelRunner(model, kv)
        histories = {}
        for index, prompt in enumerate(PROMPTS[:3]):
            ids = list(tokenizer.encode(prompt).input_ids)
            runner.prefill(f"s{index}", ids)
            histories[f"s{index}"] = ids

        new_tokens = {seq: 7 + i for i, seq in enumerate(histories)}
        for seq in histories:
            kv.prepare(seq, 1)
        logits = run_batch(model, kv, [(seq, [new_tokens[seq]]) for seq in histories])

        device = next(model.parameters()).device
        for row, seq in enumerate(histories):
            sequence = histories[seq] + [new_tokens[seq]]
            expected = forward_reference(
                model,
                torch.tensor([sequence], device=device),
                torch.ones(1, len(sequence), dtype=torch.long, device=device),
            )
            assert torch.allclose(logits[row].float(), expected[0].float(), atol=TOL)
        kv.check_invariants()

    def test_mixed_chunk_sizes_in_one_batch(self, model, tokenizer):
        kv = make_kv(model)
        runner = PagedModelRunner(model, kv)
        base = list(tokenizer.encode("history").input_ids)
        runner.prefill("decode_row", base)
        extra = list(tokenizer.encode("chunk of several tokens").input_ids)[:5]
        kv.open("prefill_row", extra[:1])
        kv.prepare("decode_row", 1)
        kv.prepare("prefill_row", len(extra))
        logits = run_batch(model, kv, [("decode_row", [3]), ("prefill_row", extra)])

        device = next(model.parameters()).device
        expected_decode = forward_reference(
            model,
            torch.tensor([base + [3]], device=device),
            torch.ones(1, len(base) + 1, dtype=torch.long, device=device),
        )
        expected_prefill = forward_reference(
            model,
            torch.tensor([extra], device=device),
            torch.ones(1, len(extra), dtype=torch.long, device=device),
        )
        assert torch.allclose(logits[0].float(), expected_decode[0].float(), atol=TOL)
        assert torch.allclose(logits[1].float(), expected_prefill[0].float(), atol=TOL)


class TestContinuousBatchingParity:

    def test_batched_greedy_outputs_equal_single_request_outputs(
        self, model, tokenizer
    ):
        scheduler = make_scheduler(model, tokenizer, make_kv(model))
        for index, prompt in enumerate(PROMPTS):
            scheduler.submit(request(f"r{index}", prompt, max_new=5))
        scheduler.run_until_idle()
        assert max(scheduler.stats.batch_sizes) > 1
        for index, prompt in enumerate(PROMPTS):
            result = scheduler.results[f"r{index}"]
            assert result.generated_token_ids == reference_ids(
                model, tokenizer, prompt, 5
            )
            assert result.status is RequestStatus.COMPLETED
        scheduler._kv.check_invariants()
        assert scheduler._kv.allocator.counts()["active"] == 0

    def test_arrival_mid_decode_is_served_correctly(self, model, tokenizer):
        scheduler = make_scheduler(model, tokenizer, make_kv(model))
        scheduler.submit(request("early", PROMPTS[1], max_new=8))
        for _ in range(3):
            scheduler.step()
        scheduler.submit(request("late", PROMPTS[2], max_new=4))
        scheduler.run_until_idle()
        assert scheduler.results["early"].generated_token_ids == reference_ids(
            model, tokenizer, PROMPTS[1], 8
        )
        assert scheduler.results["late"].generated_token_ids == reference_ids(
            model, tokenizer, PROMPTS[2], 4
        )

    def test_long_prompt_is_chunked_and_not_starved(self, model, tokenizer):
        long_prompt = " ".join(["word"] * 12)
        scheduler = make_scheduler(
            model,
            tokenizer,
            make_kv(model),
            prefill_chunk_size=4,
            max_tokens_per_step=6,
        )
        for index in range(3):
            scheduler.submit(request(f"short{index}", "a", max_new=12))
        scheduler.submit(request("long", long_prompt, max_new=3))
        first_token_step = None
        for step in range(1, 200):
            events = scheduler.step()
            if (
                any(getattr(event, "request_id", None) == "long" for event in events)
                and first_token_step is None
            ):
                first_token_step = step
            if not scheduler.has_work():
                break
        prompt_len = len(tokenizer.encode(long_prompt).input_ids)
        assert first_token_step is not None and first_token_step <= prompt_len // 4 + 4
        assert scheduler.results["long"].generated_token_ids == reference_ids(
            model, tokenizer, long_prompt, 3
        )

    def test_seeded_sampling_is_request_local(self, model, tokenizer):
        alone = make_scheduler(model, tokenizer, make_kv(model))
        alone.submit(
            request("x", PROMPTS[0], max_new=6, temperature=1.0, top_k=8), seed=42
        )
        alone.run_until_idle()

        crowded = make_scheduler(model, tokenizer, make_kv(model))
        crowded.submit(
            request("other", PROMPTS[1], max_new=6, temperature=1.0, top_k=8), seed=7
        )
        crowded.submit(
            request("x", PROMPTS[0], max_new=6, temperature=1.0, top_k=8), seed=42
        )
        crowded.submit(
            request("third", PROMPTS[3], max_new=6, temperature=1.0, top_k=8), seed=9
        )
        crowded.run_until_idle()
        assert (
            crowded.results["x"].generated_token_ids
            == alone.results["x"].generated_token_ids
        )

    def test_fake_clock_stamps_scheduling(self, model, tokenizer):
        scheduler = make_scheduler(model, tokenizer, make_kv(model))
        scheduler.submit(request("t", PROMPTS[0], max_new=2))
        scheduler.run_until_idle()
        state = scheduler.results["t"].state
        assert state.scheduled_timestamp is not None and state.scheduled_timestamp > 0
        assert state.prefill_end_time is not None


class TestAdmissionLimits:

    def test_saturated_queue_rejects_without_disturbing_accepted_work(
        self, model, tokenizer
    ):
        scheduler = make_scheduler(model, tokenizer, make_kv(model), max_waiting=2)
        scheduler.submit(request("a", PROMPTS[0]))
        scheduler.submit(request("b", PROMPTS[2]))
        with pytest.raises(QueueFullError):
            scheduler.submit(request("c", PROMPTS[3]))
        assert scheduler.stats.rejected == 1
        scheduler.run_until_idle()
        assert set(scheduler.results) == {"a", "b"}

    def test_duplicate_id_and_invalid_sampling_are_rejected_before_queueing(
        self, model, tokenizer
    ):
        scheduler = make_scheduler(model, tokenizer, make_kv(model))
        scheduler.submit(request("dup", PROMPTS[0]))
        with pytest.raises(ValueError, match="Duplicate"):
            scheduler.submit(request("dup", PROMPTS[0]))
        bad = dataclasses.replace(
            request("bad", PROMPTS[0]), sampling_params=SamplingParams(top_p=0.0)
        )
        with pytest.raises(ValueError):
            scheduler.submit(bad)
        assert len(scheduler._queue) == 1

    def test_active_sequence_cap_is_respected(self, model, tokenizer):
        scheduler = make_scheduler(
            model, tokenizer, make_kv(model), max_active_sequences=2
        )
        for index, prompt in enumerate(PROMPTS):
            scheduler.submit(request(f"r{index}", prompt, max_new=3))
        for _ in range(60):
            scheduler.step()
            assert len(scheduler._active) <= 2
            if not scheduler.has_work():
                break


class TestPreemptionAndCancellation:

    def test_preempted_requests_resume_and_match_references(self, model, tokenizer):
        kv = make_kv(model, num_blocks=12)
        scheduler = make_scheduler(model, tokenizer, kv, max_active_sequences=3)
        prompts = [PROMPTS[1], PROMPTS[3], PROMPTS[0]]
        for index, prompt in enumerate(prompts):
            scheduler.submit(request(f"p{index}", prompt, max_new=6))
        scheduler.run_until_idle()
        assert scheduler.stats.preemptions > 0
        for index, prompt in enumerate(prompts):
            result = scheduler.results[f"p{index}"]
            assert result.status is RequestStatus.COMPLETED
            assert result.generated_token_ids == reference_ids(
                model, tokenizer, prompt, 6
            )
        kv.check_invariants()
        assert kv.allocator.counts()["active"] == 0

    def test_a_request_that_can_never_fit_fails_cleanly(self, model, tokenizer):
        kv = make_kv(model, num_blocks=2)
        scheduler = make_scheduler(model, tokenizer, kv)
        scheduler.submit(request("huge", " ".join(["word"] * 10), max_new=2))
        scheduler.run_until_idle()
        result = scheduler.results["huge"]
        assert result.status is RequestStatus.FAILED
        assert "too small" in result.state.error
        assert kv.stats()["sequences"] == 0

    def test_cancel_while_waiting(self, model, tokenizer):
        scheduler = make_scheduler(model, tokenizer, make_kv(model))
        scheduler.submit(request("w", PROMPTS[0]))
        assert scheduler.cancel("w")
        assert scheduler.results["w"].finish_reason is FinishReason.CANCELLED
        assert not scheduler.has_work()

    def test_cancel_while_prefilling_releases_blocks(self, model, tokenizer):
        kv = make_kv(model)
        scheduler = make_scheduler(
            model, tokenizer, kv, prefill_chunk_size=2, max_tokens_per_step=2
        )
        scheduler.submit(request("p", " ".join(["word"] * 8), max_new=4))
        scheduler.step()
        assert scheduler._active["p"].state.status is RequestStatus.PREFILLING
        assert scheduler.cancel("p")
        assert kv.stats()["sequences"] == 0 and kv.allocator.counts()["active"] == 0
        kv.check_invariants()

    def test_cancel_while_decoding_releases_blocks(self, model, tokenizer):
        kv = make_kv(model)
        scheduler = make_scheduler(model, tokenizer, kv)
        scheduler.submit(request("d", PROMPTS[1], max_new=10))
        for _ in range(4):
            scheduler.step()
        assert scheduler._active["d"].state.status is RequestStatus.DECODING
        assert scheduler.cancel("d")
        assert kv.allocator.counts()["active"] == 0
        kv.check_invariants()

    def test_cancel_while_preempted_leaves_no_trace(self, model, tokenizer):
        kv = make_kv(model, num_blocks=12)
        scheduler = make_scheduler(model, tokenizer, kv, max_active_sequences=3)
        for index, prompt in enumerate([PROMPTS[1], PROMPTS[3]]):
            scheduler.submit(request(f"q{index}", prompt, max_new=6))
        for _ in range(50):
            scheduler.step()
            waiting = [
                row
                for row in scheduler._queue
                if row.state.status is RequestStatus.WAITING
                and row.kv_len == 0
                and row.state.generated_token_ids
            ]
            if waiting:
                assert scheduler.cancel(waiting[0].request_id)
                break
        scheduler.run_until_idle()
        assert kv.stats()["sequences"] == 0
        assert kv.allocator.counts()["active"] == 0
        kv.check_invariants()

    def test_a_failing_batch_fails_only_its_rows(self, model, tokenizer, monkeypatch):
        from custom_lllm_infereence_engine.engine.scheduler import continuous_batching

        real = continuous_batching.run_batch
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated device fault")
            return real(*args, **kwargs)

        monkeypatch.setattr(continuous_batching, "run_batch", flaky)
        kv = make_kv(model)
        scheduler = make_scheduler(model, tokenizer, kv, max_active_sequences=1)
        scheduler.submit(request("first", PROMPTS[0]))
        scheduler.submit(request("second", PROMPTS[2], max_new=3))
        scheduler.run_until_idle()
        assert scheduler.results["first"].status is RequestStatus.FAILED
        assert "simulated device fault" in scheduler.results["first"].state.error
        assert scheduler.results["second"].status is RequestStatus.COMPLETED
        assert kv.allocator.counts()["active"] == 0
