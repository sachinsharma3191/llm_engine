"""Prompt encoding, batching, decoding and incremental detokenization."""

import pytest

from custom_lllm_infereence_engine.engine.tokenizer import (
    ContextBudget,
    EncodingConfig,
    PaddingStrategy,
    PaddingTokenPolicy,
    TokenizerConfig,
    TokenizerManager,
    TruncationStrategy,
)
from tests.fixtures.tiny_lm import EOS_TOKEN, write_byte_tokenizer


@pytest.fixture(scope="module")
def byte_dir(tmp_path_factory):
    return write_byte_tokenizer(tmp_path_factory.mktemp("byte_tok"))


def make_manager(directory, **config) -> TokenizerManager:
    return TokenizerManager(
        TokenizerConfig(str(directory), local_files_only=True, **config)
    )


@pytest.fixture
def manager(byte_dir):
    return make_manager(byte_dir)


class TestEncodePrompt:

    def test_round_trip_returns_the_prompt_text(self, manager):
        encoded = manager.encode("hello")
        assert manager.decode(encoded.input_ids) == "hello"

    def test_unpadded_prompt_has_all_ones_mask(self, manager):
        encoded = manager.encode("abc")
        assert encoded.attention_mask == (1, 1, 1)
        assert len(encoded.input_ids) == 3

    def test_zero_token_prompt_is_rejected(self, manager):
        with pytest.raises(ValueError, match="zero tokens"):
            manager.encode("")

    def test_non_string_prompt_is_rejected(self, manager):
        with pytest.raises(TypeError):
            manager.encode(42)

    def test_unicode_prompt_round_trips(self, manager):
        text = "héllo 世界 🙂"
        assert manager.decode(manager.encode(text).input_ids) == text

    def test_context_budget_rejects_an_oversized_prompt(self, manager):
        with pytest.raises(ValueError, match="exceed context limit"):
            manager.encode("abcdef", budget=ContextBudget(model_context_limit=4))

    def test_context_budget_accepts_a_prompt_at_the_limit(self, manager):
        encoded = manager.encode("abcd", budget=ContextBudget(model_context_limit=4))
        assert len(encoded.input_ids) == 4

    def test_right_truncation_keeps_the_prefix(self, manager):
        encoding = EncodingConfig(
            truncation=TruncationStrategy.LONGEST_FIRST, max_length=3
        )
        encoded = manager.encode("abcdef", encoding)
        assert manager.decode(encoded.input_ids) == "abc"

    def test_left_truncation_keeps_the_suffix(self, byte_dir):
        manager = make_manager(byte_dir, truncation_side="left")
        encoding = EncodingConfig(
            truncation=TruncationStrategy.LONGEST_FIRST, max_length=3
        )
        assert manager.decode(manager.encode("abcdef", encoding).input_ids) == "def"

    def test_max_length_padding_on_the_right(self, manager):
        encoding = EncodingConfig(padding=PaddingStrategy.MAX_LENGTH, max_length=5)
        encoded = manager.encode("ab", encoding)
        pad = manager.special_token_info.effective_pad.token_id
        assert encoded.input_ids == (*manager.encode("ab").input_ids, pad, pad, pad)
        assert encoded.attention_mask == (1, 1, 0, 0, 0)

    def test_max_length_padding_on_the_left(self, byte_dir):
        manager = make_manager(byte_dir, padding_side="left")
        encoding = EncodingConfig(padding=PaddingStrategy.MAX_LENGTH, max_length=4)
        encoded = manager.encode("ab", encoding)
        assert encoded.attention_mask == (0, 0, 1, 1)
        assert manager.decode(encoded.input_ids[2:]) == "ab"

    def test_padding_without_an_available_pad_token_is_rejected(self, byte_dir):
        manager = make_manager(
            byte_dir, padding_token_policy=PaddingTokenPolicy.DISABLED
        )
        encoding = EncodingConfig(padding=PaddingStrategy.MAX_LENGTH, max_length=4)
        with pytest.raises(ValueError, match="Padding unavailable"):
            manager.encode("ab", encoding)


class TestEncodeBatch:

    def test_padded_batch_aligns_lengths_with_masks(self, manager):
        encoding = EncodingConfig(padding=PaddingStrategy.LONGEST, max_length=8)
        batch = manager.encode_batch(["a", "abcd"], encoding)
        assert batch.sequence_length == 4
        assert batch.attention_mask == ((1, 0, 0, 0), (1, 1, 1, 1))

    def test_unpadded_batch_with_unequal_lengths_is_rejected(self, manager):
        with pytest.raises(ValueError, match="different lengths"):
            manager.encode_batch(["a", "abc"])

    def test_empty_batch_is_rejected(self, manager):
        with pytest.raises(ValueError, match="at least one"):
            manager.encode_batch([])

    def test_batch_with_a_zero_token_prompt_is_rejected(self, manager):
        with pytest.raises(ValueError, match="zero tokens"):
            manager.encode_batch(["a", ""])

    def test_batch_budget_applies_to_every_row(self, manager):
        with pytest.raises(ValueError, match="exceed context limit"):
            manager.encode_batch(
                ["ab", "abcdef"], budget=ContextBudget(model_context_limit=3)
            )


class TestDecode:

    def test_unknown_token_id_is_rejected(self, manager):
        with pytest.raises(ValueError, match="Invalid tokenizer token ID"):
            manager.decode([10_000])

    def test_non_integer_token_is_rejected(self, manager):
        with pytest.raises(TypeError):
            manager.decode(["a"])

    def test_skip_special_tokens_removes_eos(self, manager):
        eos = manager.special_token_info.eos.token_id
        ids = [*manager.encode("hi").input_ids, eos]
        assert manager.decode(ids) == f"hi{EOS_TOKEN}"
        assert manager.decode(ids, skip_special_tokens=True) == "hi"


class TestIncrementalDecoder:

    @pytest.mark.parametrize("text", ["plain ascii", "héllo wörld", "世界 🙂🙂"])
    def test_stream_concatenation_matches_full_decode(self, manager, text):
        ids = manager.encode(text).input_ids
        decoder = manager.incremental_decoder()
        streamed = "".join(decoder.push(token) for token in ids) + decoder.finish()
        assert streamed == manager.decode(ids, skip_special_tokens=True) == text

    def test_partial_character_is_held_until_complete(self, manager):
        # "é" is two UTF-8 bytes, so the first byte alone is not text yet.
        first, second = manager.encode("é").input_ids
        decoder = manager.incremental_decoder()
        assert decoder.push(first) == ""
        assert decoder.push(second) == "é"
        assert decoder.finish() == ""

    def test_finish_flushes_an_unfinished_character(self, manager):
        first, _ = manager.encode("é").input_ids
        decoder = manager.incremental_decoder()
        assert decoder.push(first) == ""
        assert decoder.finish() != ""

    def test_push_rejects_an_invalid_id(self, manager):
        with pytest.raises(ValueError):
            manager.incremental_decoder().push(10_000)
