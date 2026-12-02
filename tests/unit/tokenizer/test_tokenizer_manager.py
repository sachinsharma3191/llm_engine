from unittest.mock import patch

import pytest

from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)


def test_initialize_one_backend(backend, tmp_path):
    config = TokenizerConfig(
        "test",
        revision="branch",
        use_fast=True,
        local_files_only=True,
        cache_dir=tmp_path,
        padding_side="right",
        truncation_side="left",
    )
    with patch(
        "transformers.AutoTokenizer.from_pretrained", return_value=backend
    ) as load:
        manager = TokenizerManager(config, model_vocab_size=20)
    load.assert_called_once_with(
        "test",
        revision="branch",
        use_fast=True,
        trust_remote_code=False,
        local_files_only=True,
        cache_dir=tmp_path,
    )
    assert manager.config is config
    assert manager.tokenizer is backend
    assert manager.tokenizer_type is type(backend)
    assert not manager.is_fast
    assert (backend.padding_side, backend.truncation_side) == ("right", "left")
    assert manager.vocabulary_info.is_model_compatible
    assert manager.vocabulary_size == 6
    assert manager.valid_token_ids == frozenset({1, 3, 8, 12, 19})
    assert manager.id_to_token(manager.token_to_id("alias")) == "<role>"
    assert manager.is_valid_token_id(12) and not manager.is_valid_token_id(2)
    manager.validate_token_id(12)
    manager.validate_model_vocabulary(20)
    assert manager.special_token_info.bos_token_id == 3
    assert manager.is_special_token(3) and manager.is_eos_token(8)
    with pytest.raises(ValueError, match="Padding unavailable"):
        manager.validate_padding_available()
    backend.add_tokens.assert_not_called()
    backend.add_special_tokens.assert_not_called()


def test_defaults_are_preserved(backend):
    backend.is_fast = True
    with patch(
        "transformers.AutoTokenizer.from_pretrained", return_value=backend
    ) as load:
        manager = TokenizerManager(
            TokenizerConfig("test", use_fast=False, trust_remote_code=True)
        )
    assert load.call_args.kwargs["use_fast"] is False
    assert load.call_args.kwargs["trust_remote_code"] is True
    assert manager.is_fast
    assert manager.vocabulary_info.is_model_compatible is None
    assert (backend.padding_side, backend.truncation_side) == ("left", "right")


def test_load_errors_propagate_and_invalid_config_is_not_loaded():
    error = OSError("unavailable")
    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=error) as load:
        with pytest.raises(TypeError, match="TokenizerConfig"):
            TokenizerManager("test")
        load.assert_not_called()
        with pytest.raises(OSError) as caught:
            TokenizerManager(TokenizerConfig("test"))
        assert caught.value is error


@pytest.mark.parametrize("kwargs", [{"model_vocab_size": 19}, {"model_eos": 2}])
def test_no_partial_manager_on_failure(backend, kwargs):
    candidate = TokenizerManager.__new__(TokenizerManager)
    with patch(
        "transformers.AutoTokenizer.from_pretrained", return_value=backend
    ) as load:
        with pytest.raises(ValueError):
            candidate.__init__(TokenizerConfig("test"), **kwargs)
    load.assert_called_once()
    assert vars(candidate) == {}


def test_load_local_saved_tokenizer(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocabulary = {"[UNK]": 0, "[EOS]": 1, "word": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(tmp_path)
    manager = TokenizerManager(TokenizerConfig(tmp_path, local_files_only=True))
    assert manager.is_fast
    assert manager.tokenizer.get_vocab() == vocabulary
    assert manager.token_to_id("[UNK]") == manager.special_token_info.unk_token_id == 0
    assert manager.is_eos_token(1)
    assert not manager.special_token_info.padding_available
