from unittest.mock import MagicMock

import pytest


@pytest.fixture
def backend():
    tokenizer = MagicMock()
    vocab = {
        "<unk>": 1,
        "<start>": 3,
        "<end>": 8,
        "<role>": 12,
        "alias": 12,
        "word": 19,
    }
    tokenizer.vocab_size = 4
    tokenizer.__len__.return_value = 6
    tokenizer.get_vocab.return_value = vocab
    tokenizer.get_added_vocab.return_value = {"<unk>": 1, "<end>": 8, "<role>": 12}
    tokenizer.convert_tokens_to_ids.side_effect = lambda token: vocab.get(token, 1)
    tokenizer.convert_ids_to_tokens.side_effect = {
        1: "<unk>",
        3: "<start>",
        8: "<end>",
        12: "<role>",
        19: "word",
    }.get
    for role, token in {
        "bos": "<start>",
        "eos": "<end>",
        "pad": None,
        "unk": "<unk>",
        "sep": None,
        "cls": None,
        "mask": None,
    }.items():
        setattr(tokenizer, f"{role}_token", token)
        setattr(tokenizer, f"{role}_token_id", vocab.get(token))
    tokenizer.extra_special_tokens = ["<role>"]
    tokenizer.extra_special_tokens_ids = [12]
    tokenizer.all_special_tokens = ["<start>", "<end>", "<unk>", "<role>"]
    tokenizer.all_special_ids = [3, 8, 1, 12]
    tokenizer.is_fast = False
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "right"
    return tokenizer
