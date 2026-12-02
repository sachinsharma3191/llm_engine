"""Phase 1 parity against the real cached Qwen2.5-0.5B checkpoint.

Loads roughly 1 GB, so it runs only when asked:

    RUN_MODEL_TESTS=1 HF_HUB_OFFLINE=1 uv run pytest -q tests/integration/test_qwen_generation.py
    RUN_MODEL_TESTS=1 QWEN_TEST_DEVICE=cpu ... # forces the CPU numerical oracle

The checkpoint revision is the cached snapshot 060db6499f32faf8b98477b0a26969ef7d8b9987.
"""

import os

import pytest
import torch
from transformers import GenerationConfig

from custom_lllm_infereence_engine.engine.executor import forward_reference, prefill
from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="set RUN_MODEL_TESTS=1 to load the real Qwen2.5-0.5B checkpoint",
)


@pytest.fixture(scope="module")
def device():
    """Auto-detected, or forced with QWEN_TEST_DEVICE=cpu|mps|cuda."""
    override = os.environ.get("QWEN_TEST_DEVICE")
    return torch.device(override) if override else DeviceManager.detect_device()


@pytest.fixture(scope="module")
def loaded(device):
    return ModelLoader.load(MODEL_ID, device, PrecisionType.FP32)


@pytest.fixture(scope="module")
def tokenizer():
    return TokenizerManager(TokenizerConfig(MODEL_ID, local_files_only=True))


def test_cached_prefill_matches_full_recompute_on_real_weights(
    loaded, tokenizer, device
):
    ids = torch.tensor([tokenizer.encode(PROMPT).input_ids], device=device)
    mask = torch.ones_like(ids)
    cached = prefill(loaded.model, ids, mask).logits
    reference = forward_reference(loaded.model, ids, mask)
    assert torch.allclose(cached.float(), reference.float(), atol=1e-3)


def test_greedy_generation_matches_model_generate(loaded, tokenizer, device):
    ids = torch.tensor([tokenizer.encode(PROMPT).input_ids], device=device)
    eos = tokenizer.special_token_info.eos.token_id
    expected = loaded.model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        generation_config=GenerationConfig(
            do_sample=False,
            max_new_tokens=8,
            eos_token_id=eos,
            pad_token_id=eos,
            repetition_penalty=1.0,
        ),
    )[0, ids.shape[1] :].tolist()

    engine = GenerationEngine(loaded.model, tokenizer)
    request = InferenceRequest(
        prompt=PROMPT,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=8),
    )
    result = engine.generate(request)
    assert list(result.generated_token_ids) == expected
    assert result.text == tokenizer.decode(expected, skip_special_tokens=True)


def test_unicode_prompt_streams_the_same_text(loaded, tokenizer):
    engine = GenerationEngine(loaded.model, tokenizer)
    request = InferenceRequest(
        prompt="日本語のテスト 🙂 café",
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=10),
    )
    result = engine.generate(request)
    decoder = tokenizer.incremental_decoder()
    streamed = (
        "".join(decoder.push(t) for t in result.generated_token_ids) + decoder.finish()
    )
    assert streamed == result.text
