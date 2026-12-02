from dataclasses import FrozenInstanceError

import pytest
from transformers.tokenization_utils_base import VERY_LARGE_INTEGER

from custom_lllm_infereence_engine.engine.tokenizer import (
    ContextBudget,
    EncodingConfig,
    PaddingStrategy,
    PaddingTokenPolicy,
    TokenizerConfig,
    TruncationStrategy,
)


def test_config_is_immutable(tmp_path):
    eos = [1, 1, 2]
    config = TokenizerConfig(tmp_path, cache_dir=tmp_path, eos_override=eos)
    eos.append(3)
    assert config.eos_override == (1, 1, 2)
    assert config.model_id == config.cache_dir == tmp_path
    assert config.use_fast and not config.trust_remote_code
    assert config.padding_token_policy is PaddingTokenPolicy.REQUIRE_EXISTING
    with pytest.raises(FrozenInstanceError):
        config.use_fast = False
    encoding = EncodingConfig()
    assert encoding.truncation is TruncationStrategy.NONE
    with pytest.raises(FrozenInstanceError):
        encoding.max_length = 4
    with pytest.raises(FrozenInstanceError):
        ContextBudget(20).model_context_limit = 10


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("model_id", " ", ValueError),
        ("model_id", 1, TypeError),
        ("use_fast", 1, TypeError),
        ("trust_remote_code", 0, TypeError),
        ("local_files_only", "false", TypeError),
        ("revision", False, TypeError),
        ("revision", "", ValueError),
        ("revision", "x\0", ValueError),
        ("cache_dir", 1, TypeError),
        ("cache_dir", "", ValueError),
        ("padding_side", "middle", ValueError),
        ("truncation_side", True, ValueError),
        ("padding_token_policy", "disabled", TypeError),
        ("eos_override", -1, ValueError),
        ("eos_override", True, TypeError),
        ("eos_override", "1", TypeError),
        ("eos_override", [1.0], TypeError),
        ("eos_override", [[1]], TypeError),
        ("pad_eos_token_id", 1, ValueError),
        ("pad_eos_token_id", False, TypeError),
    ],
)
def test_invalid_tokenizer_config(field, value, error):
    with pytest.raises(error):
        TokenizerConfig(**({"model_id": "test"} | {field: value}))


def test_cache_path_cannot_be_a_file(tmp_path):
    file_path = tmp_path / "file"
    file_path.touch()
    with pytest.raises(ValueError, match="directory"):
        TokenizerConfig("test", cache_dir=file_path)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"max_length": True}, TypeError),
        ({"max_length": 0}, ValueError),
        ({"max_length": -1}, ValueError),
        ({"add_special_tokens": 1}, TypeError),
        ({"return_attention_mask": 1}, TypeError),
        ({"padding": "longest"}, TypeError),
        ({"truncation": "longest_first"}, TypeError),
        ({"padding": PaddingStrategy.MAX_LENGTH}, ValueError),
        ({"truncation": TruncationStrategy.LONGEST_FIRST}, ValueError),
    ],
)
def test_invalid_encoding_config(overrides, error):
    with pytest.raises(error):
        EncodingConfig(**overrides)


def test_explicit_encoding_length():
    config = EncodingConfig(
        padding=PaddingStrategy.MAX_LENGTH,
        truncation=TruncationStrategy.LONGEST_FIRST,
        max_length=16,
        add_special_tokens=False,
        return_attention_mask=False,
    )
    assert config.max_length == 16
    assert not config.add_special_tokens and not config.return_attention_mask
    assert EncodingConfig(padding=PaddingStrategy.LONGEST).max_length is None


@pytest.mark.parametrize(
    ("engine", "tokenizer", "effective"),
    [
        (None, None, 32),
        (64, None, 32),
        (16, None, 16),
        (16, 10, 10),
        (None, VERY_LARGE_INTEGER, 32),
    ],
)
def test_context_budget(engine, tokenizer, effective):
    budget = ContextBudget(32, engine, tokenizer)
    assert budget.effective_context_limit == effective
    assert (
        budget.remaining_capacity(3)
        == budget.max_available_output_tokens(3)
        == effective - 3
    )
    budget.validate(3, effective - 3)
    assert budget.remaining_capacity(effective) == 0
    with pytest.raises(ValueError, match="exceed"):
        budget.validate(3, effective - 2)
    with pytest.raises(ValueError, match="exceed"):
        budget.remaining_capacity(effective + 1)


@pytest.mark.parametrize("limits", [(False,), (10, 0), (10, None, -1)])
def test_invalid_context_limits(limits):
    with pytest.raises((TypeError, ValueError)):
        ContextBudget(*limits)


@pytest.mark.parametrize("counts", [(False, 1), (1, True), (-1, 1), (1, -1)])
def test_invalid_request_counts(counts):
    with pytest.raises((TypeError, ValueError)):
        ContextBudget(10).validate(*counts)
