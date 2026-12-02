"""Phase 1 acceptance: single-request generation against a tiny offline model.

Runs on every available device (CPU always, MPS and CUDA when present). The
model is a seeded random Llama over a byte tokenizer, so it needs no network.
"""

import dataclasses

import pytest
import torch
from transformers import GenerationConfig

from custom_lllm_infereence_engine.engine.executor import (
    decode_step,
    forward_reference,
    prefill,
)
from custom_lllm_infereence_engine.engine.runtime import engine as engine_module
from custom_lllm_infereence_engine.engine.runtime.engine import (
    ExecutionMode,
    FinishReason,
    GenerationEngine,
)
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

PROMPT = "Once upon"
PARITY_ATOL = 1e-4


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    return write_byte_tokenizer(tmp_path_factory.mktemp("gen_tok"))


@pytest.fixture(scope="module")
def tokenizer(tokenizer_dir):
    return TokenizerManager(TokenizerConfig(str(tokenizer_dir), local_files_only=True))


@pytest.fixture(params=available_devices())
def device(request):
    return torch.device(request.param)


@pytest.fixture
def model(device):
    return build_tiny_model(seed=0).to(device)


def make_engine(model, tokenizer, **kwargs) -> GenerationEngine:
    return GenerationEngine(model, tokenizer, **kwargs)


def greedy(max_new_tokens: int = 6, **overrides) -> InferenceRequest:
    params = SamplingParams(temperature=0.0, max_new_tokens=max_new_tokens)
    return InferenceRequest(
        prompt=PROMPT, sampling_params=dataclasses.replace(params, **overrides)
    )


def encode_prompt_ids(tokenizer) -> list[int]:
    return list(tokenizer.encode(PROMPT).input_ids)


class TestLogitsParity:
    """The cached path must match the full-recompute oracle at every step."""

    def test_prefill_and_decode_match_full_recompute(self, model, tokenizer, device):
        ids = torch.tensor([encode_prompt_ids(tokenizer)], device=device)
        mask = torch.ones_like(ids)
        step = prefill(model, ids, mask)
        reference = forward_reference(model, ids, mask)
        assert torch.allclose(step.logits.float(), reference.float(), atol=PARITY_ATOL)

        sequence = ids
        cache = step.cache
        for _ in range(4):
            token = step.logits.argmax(dim=-1, keepdim=True)
            sequence = torch.cat([sequence, token], dim=1)
            mask = torch.ones_like(sequence)
            logits, cache = decode_step(model, token, mask, cache)
            reference = forward_reference(model, sequence, mask)
            assert torch.allclose(logits.float(), reference.float(), atol=PARITY_ATOL)
            step = type(step)(logits=logits, cache=cache)

    def test_left_padding_leaves_last_logits_unchanged(self, model, tokenizer, device):
        """Masked pad tokens must not shift positions or attention for real tokens."""
        ids = encode_prompt_ids(tokenizer)
        pad = tokenizer.special_token_info.effective_pad.token_id
        plain = prefill(
            model,
            torch.tensor([ids], device=device),
            torch.ones(1, len(ids), dtype=torch.long, device=device),
        ).logits
        padded = prefill(
            model,
            torch.tensor([[pad] * 3 + ids], device=device),
            torch.tensor([[0] * 3 + [1] * len(ids)], device=device),
        ).logits
        assert torch.allclose(plain.float(), padded.float(), atol=PARITY_ATOL)

    def test_prefill_rejects_mismatched_mask(self, model, device):
        ids = torch.tensor([[1, 2, 3]], device=device)
        with pytest.raises(ValueError, match="must match"):
            prefill(model, ids, torch.ones(1, 2, dtype=torch.long, device=device))


class TestGreedyParity:

    def test_cached_and_recompute_produce_identical_ids(self, model, tokenizer):
        engine = make_engine(model, tokenizer)
        cached = engine.generate(greedy(), mode=ExecutionMode.CACHED)
        recompute = engine.generate(greedy(), mode=ExecutionMode.RECOMPUTE)
        assert cached.generated_token_ids == recompute.generated_token_ids
        assert len(cached.generated_token_ids) == 6

    def test_matches_model_generate_with_identical_settings(
        self, model, tokenizer, device
    ):
        ids = torch.tensor([encode_prompt_ids(tokenizer)], device=device)
        eos = tokenizer.special_token_info.eos.token_id
        expected = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            generation_config=GenerationConfig(
                do_sample=False,
                max_new_tokens=6,
                eos_token_id=eos,
                pad_token_id=eos,
                repetition_penalty=1.0,
            ),
        )[0, ids.shape[1] :].tolist()
        result = make_engine(model, tokenizer).generate(greedy(6))
        assert list(result.generated_token_ids) == expected


class TestStopPolicy:

    def test_length_limit_finishes_with_length(self, model, tokenizer):
        result = make_engine(model, tokenizer).generate(greedy(max_new_tokens=3))
        assert result.finish_reason is FinishReason.LENGTH
        assert result.status is RequestStatus.COMPLETED
        assert len(result.generated_token_ids) == 3

    def test_eos_is_emitted_then_stops(self, model, tokenizer):
        first = make_engine(model, tokenizer).generate(greedy(1)).generated_token_ids[0]
        stopping = TokenizerManager(
            TokenizerConfig(
                tokenizer.config.model_id,
                local_files_only=True,
                eos_override=first,
            )
        )
        result = make_engine(model, stopping).generate(greedy(6))
        assert result.finish_reason is FinishReason.EOS
        assert result.generated_token_ids == (first,)
        assert result.text == ""
        assert result.status is RequestStatus.COMPLETED


class TestSeededSampling:

    def sampled(self, **overrides) -> InferenceRequest:
        params = SamplingParams(temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=8)
        return InferenceRequest(
            prompt=PROMPT, sampling_params=dataclasses.replace(params, **overrides)
        )

    def test_same_seed_reproduces_the_sequence(self, model, tokenizer):
        engine = make_engine(model, tokenizer)
        first = engine.generate(self.sampled(), seed=7)
        second = engine.generate(self.sampled(), seed=7)
        assert first.generated_token_ids == second.generated_token_ids

    def test_top_k_one_is_greedy_for_any_seed(self, model, tokenizer):
        engine = make_engine(model, tokenizer)
        greedy_ids = engine.generate(greedy(8)).generated_token_ids
        sampled = engine.generate(self.sampled(top_k=1), seed=123)
        assert sampled.generated_token_ids == greedy_ids

    def test_sampling_state_is_request_local(self, model, tokenizer):
        engine = make_engine(model, tokenizer)
        alone = engine.generate(self.sampled(), seed=5).generated_token_ids
        engine.generate(self.sampled(), seed=99)
        again = engine.generate(self.sampled(), seed=5).generated_token_ids
        assert alone == again


class TestInvalidInput:

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=-0.1),
            SamplingParams(top_k=-1),
            SamplingParams(top_p=0.0),
            SamplingParams(top_p=1.5),
            SamplingParams(max_new_tokens=0),
        ],
    )
    def test_invalid_sampling_is_rejected_before_any_work(
        self, model, tokenizer, params
    ):
        request = InferenceRequest(prompt=PROMPT, sampling_params=params)
        with pytest.raises((ValueError, TypeError)):
            make_engine(model, tokenizer).generate(request)

    def test_negative_seed_is_rejected(self, model, tokenizer):
        with pytest.raises(ValueError, match="seed"):
            make_engine(model, tokenizer).generate(greedy(), seed=-1)

    def test_context_overflow_is_rejected(self, model, tokenizer):
        engine = make_engine(model, tokenizer, context_limit=10)
        with pytest.raises(ValueError, match="exceed context limit"):
            engine.generate(greedy(max_new_tokens=8))

    def test_prompt_longer_than_context_is_rejected(self, model, tokenizer):
        engine = make_engine(model, tokenizer, context_limit=4)
        with pytest.raises(ValueError, match="exceed context limit"):
            engine.generate(greedy())

    def test_empty_prompt_is_rejected(self, model, tokenizer):
        request = InferenceRequest(
            prompt="", sampling_params=SamplingParams(temperature=0.0)
        )
        with pytest.raises(ValueError, match="zero tokens"):
            make_engine(model, tokenizer).generate(request)

    def test_engine_requires_a_context_limit_when_model_reports_none(self, tokenizer):
        bare = torch.nn.Linear(2, 2)
        with pytest.raises(ValueError, match="context_limit"):
            GenerationEngine(bare, tokenizer)

    def test_engine_requires_a_tokenizer_manager(self, model):
        with pytest.raises(TypeError):
            GenerationEngine(model, object())


class TestLifecycle:

    def test_cancellation_mid_decode_reports_cancelled(self, model, tokenizer):
        calls = {"n": 0}

        def cancel_after_two_steps() -> bool:
            calls["n"] += 1
            return calls["n"] >= 3

        result = make_engine(model, tokenizer).generate(
            greedy(10), cancel_check=cancel_after_two_steps
        )
        assert result.status is RequestStatus.CANCELLED
        assert result.finish_reason is FinishReason.CANCELLED
        assert 0 < len(result.generated_token_ids) < 10
        assert result.state.completion_time is not None

    def test_cancellation_before_prefill_generates_nothing(self, model, tokenizer):
        result = make_engine(model, tokenizer).generate(
            greedy(), cancel_check=lambda: True
        )
        assert result.status is RequestStatus.CANCELLED
        assert result.generated_token_ids == ()
        assert result.state.prefill_start_time is None

    def test_execution_failure_is_reported_on_the_result(
        self, model, tokenizer, monkeypatch
    ):
        def boom(*args, **kwargs):
            raise RuntimeError("simulated device fault")

        monkeypatch.setattr(engine_module, "decode_step", boom)
        result = make_engine(model, tokenizer).generate(greedy())
        assert result.status is RequestStatus.FAILED
        assert result.finish_reason is FinishReason.FAILED
        assert "simulated device fault" in result.state.error
        assert result.state.is_terminal()

    def test_timing_is_recorded_per_token(self, model, tokenizer):
        result = make_engine(model, tokenizer).generate(greedy(4))
        state = result.state
        assert state.prefill_start_time <= state.prefill_end_time
        assert state.first_token_time is not None
        assert len(state.token_timestamps) == len(result.generated_token_ids) == 4
        assert state.get_ttft() >= 0
        assert state.get_e2e_latency() >= state.get_ttft()

    def test_unicode_stream_matches_result_text(self, model, tokenizer):
        result = make_engine(model, tokenizer).generate(greedy(12))
        decoder = tokenizer.incremental_decoder()
        streamed = (
            "".join(decoder.push(t) for t in result.generated_token_ids)
            + decoder.finish()
        )
        assert streamed == result.text

    def test_model_is_left_in_eval_mode(self, model, tokenizer):
        model.train()
        make_engine(model, tokenizer)
        assert model.training is False
