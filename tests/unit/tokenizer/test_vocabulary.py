from dataclasses import FrozenInstanceError

import pytest

from custom_lllm_infereence_engine.engine.tokenizer import VocabularyManager


def test_vocab_metadata_and_sparse_lookup(backend):
    vocabulary = VocabularyManager(backend)
    info = vocabulary.get_vocabulary_info()
    assert (info.base_vocab_size, info.total_vocab_size, info.added_token_count) == (
        4,
        6,
        3,
    )
    assert (
        info.minimum_token_id,
        info.maximum_token_id,
        info.unique_token_id_count,
    ) == (1, 19, 5)
    assert info.is_model_compatible is None
    assert vocabulary.valid_token_ids == frozenset({1, 3, 8, 12, 19})
    assert isinstance(vocabulary.valid_token_ids, frozenset)
    assert vocabulary.token_to_id("alias") == vocabulary.token_to_id("<role>") == 12
    assert vocabulary.token_to_id("<unk>") == 1
    assert backend.convert_tokens_to_ids("missing") == 1
    assert vocabulary.id_to_token(12) == "<role>"
    assert vocabulary.id_to_token(1) == "<unk>"
    assert not vocabulary.is_valid_token_id(True)
    assert not vocabulary.is_valid_token_id(2)
    with pytest.raises(ValueError, match="Unknown token"):
        vocabulary.token_to_id("missing")
    with pytest.raises(TypeError, match="string"):
        vocabulary.token_to_id(12)
    with pytest.raises(ValueError, match="Invalid tokenizer token ID"):
        vocabulary.id_to_token(2)
    with pytest.raises(FrozenInstanceError):
        info.base_vocab_size = 0
    backend.get_vocab.assert_called_once()
    backend.get_added_vocab.assert_called_once()


def test_invalid_reverse_representation(backend):
    vocabulary = VocabularyManager(backend)
    backend.convert_ids_to_tokens.side_effect = None
    backend.convert_ids_to_tokens.return_value = None
    with pytest.raises(ValueError, match="Cannot resolve"):
        vocabulary.id_to_token(12)


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        ({}, ValueError),
        ({"": 0}, ValueError),
        ({3: 0}, ValueError),
        ({"bad": -1}, ValueError),
        ({"bad": False}, TypeError),
        ({"bad": 1.5}, TypeError),
    ],
)
def test_invalid_vocab(backend, raw, error):
    backend.get_vocab.return_value = raw
    with pytest.raises(error):
        VocabularyManager(backend)


def test_model_dimension(backend):
    vocab = VocabularyManager(backend)
    assert vocab.get_vocabulary_info(19).is_model_compatible is False
    assert vocab.get_vocabulary_info(20).is_model_compatible is True
    assert vocab.get_vocabulary_info(32).is_model_compatible is True
    vocab.validate_model_vocabulary(20)
    vocab.validate_model_vocabulary(32)
    with pytest.raises(ValueError, match="Maximum tokenizer token ID 19"):
        vocab.validate_model_vocabulary(19)
    with pytest.raises(TypeError):
        vocab.validate_model_vocabulary(True)
    with pytest.raises(ValueError):
        vocab.get_vocabulary_info(0)
