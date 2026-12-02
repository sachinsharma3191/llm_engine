"""Real tokenizer/config-only tests. Enable with RUN_MODEL_TESTS=1."""

import os

import pytest
from transformers import AutoConfig, GenerationConfig

from custom_lllm_infereence_engine.engine.tokenizer import (
    EOSSource,
    PaddingTokenPolicy,
    TokenizerConfig,
    TokenizerManager,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="set RUN_MODEL_TESTS=1 to load the real tokenizer and configuration files",
)


def test_qwen_tokenizer_metadata_and_cached_offline_reload():
    model = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=False)
    generation = GenerationConfig.from_pretrained(MODEL_ID)
    metadata = dict(
        model_vocab_size=model.vocab_size,
        model_output_vocab_size=model.vocab_size,
        model_eos=model.eos_token_id,
        generation_eos=generation.eos_token_id,
    )
    online = TokenizerManager(TokenizerConfig(MODEL_ID), **metadata)
    offline = TokenizerManager(
        TokenizerConfig(MODEL_ID, local_files_only=True), **metadata
    )
    backend = online.tokenizer
    original_vocab = backend.get_vocab()
    assert online.is_fast and offline.is_fast
    assert online.tokenizer_type is offline.tokenizer_type
    assert online.vocabulary_info == offline.vocabulary_info
    info = offline.vocabulary_info
    assert info.base_vocab_size == backend.vocab_size
    assert info.total_vocab_size == len(backend)
    assert info.added_token_count == len(backend.get_added_vocab()) > 0
    assert (
        offline.valid_token_ids
        == online.valid_token_ids
        == frozenset(original_vocab.values())
    )
    assert info.is_model_compatible
    offline.validate_model_vocabulary(model.vocab_size)

    assert online.special_token_info == offline.special_token_info
    special = offline.special_token_info
    assert special.all_special_token_ids == frozenset(backend.all_special_ids)
    assert special.additional_special_token_ids == tuple(
        backend.extra_special_tokens_ids
    )
    assert special.additional_special_token_ids
    assert special.eos_source is EOSSource.GENERATION
    expected = generation.eos_token_id
    assert special.eos_token_ids == (
        frozenset({expected}) if isinstance(expected, int) else frozenset(expected)
    )
    assert special.padding_policy is PaddingTokenPolicy.REQUIRE_EXISTING
    assert not special.reused_eos_as_pad
    assert special.effective_pad.token_id == backend.pad_token_id
    for token, token_id in backend.get_added_vocab().items():
        assert offline.token_to_id(token) == token_id
        assert offline.id_to_token(token_id) == backend.convert_ids_to_tokens(token_id)
    assert offline.tokenizer.get_vocab() == backend.get_vocab() == original_vocab
