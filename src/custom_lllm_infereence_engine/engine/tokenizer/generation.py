"""Generation-facing tokenizer paths: prompt encoding, batching and detokenization.

Everything here consumes a ``TokenizerManager`` and returns plain Python
structures, so the runtime can hand token IDs to the model without touching
the Hugging Face backend directly.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .tokenizer_config import (
    ContextBudget,
    EncodingConfig,
    PaddingStrategy,
    TruncationStrategy,
)

if TYPE_CHECKING:
    from .tokenizer_manager import TokenizerManager

REPLACEMENT_CHARACTER = "�"


@dataclass(frozen=True, slots=True)
class EncodedPrompt:
    """One encoded sequence. ``attention_mask`` is 1 for real tokens, 0 for padding."""

    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EncodedBatch:
    """A rectangular batch of encoded sequences sharing one length."""

    input_ids: tuple[tuple[int, ...], ...]
    attention_mask: tuple[tuple[int, ...], ...]

    @property
    def sequence_length(self) -> int:
        return len(self.input_ids[0]) if self.input_ids else 0


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text


def _check_token_ids(manager: "TokenizerManager", token_ids: object) -> list[int]:
    if isinstance(token_ids, (str, bytes)) or not hasattr(token_ids, "__iter__"):
        raise TypeError("token_ids must be a sequence of integers")
    ids = list(token_ids)
    for token_id in ids:
        if type(token_id) is not int:
            raise TypeError(f"token ID must be an integer, got {token_id!r}")
        manager.validate_token_id(token_id)
    return ids


def _truncate(ids: list[int], limit: int, side: str) -> list[int]:
    """Keep ``limit`` tokens, dropping from the side Hugging Face would truncate."""
    if len(ids) <= limit:
        return ids
    if side == "left":
        return ids[-limit:]
    return ids[:limit]


def _pad_rows(
    manager: "TokenizerManager",
    rows: list[list[int]],
    encoding: EncodingConfig,
) -> EncodedBatch:
    """Pad rows to a common length using the configured pad token and side."""
    if encoding.padding is PaddingStrategy.MAX_LENGTH:
        target = encoding.max_length
    else:
        target = max(len(row) for row in rows)

    if encoding.padding is PaddingStrategy.NONE:
        if any(len(row) != len(rows[0]) for row in rows):
            raise ValueError(
                "Sequences have different lengths; enable padding to batch them"
            )
        ones = tuple(1 for _ in rows[0])
        return EncodedBatch(
            tuple(tuple(row) for row in rows),
            tuple(ones for _ in rows),
        )

    if any(len(row) > target for row in rows):
        raise ValueError(f"Sequence exceeds padding target length {target}")

    manager.validate_padding_available()
    pad_id = manager.special_token_info.effective_pad.token_id
    side = manager.tokenizer.padding_side or "right"

    padded_ids = []
    masks = []
    for row in rows:
        fill = target - len(row)
        if side == "left":
            padded_ids.append(tuple([pad_id] * fill + row))
            masks.append(tuple([0] * fill + [1] * len(row)))
        else:
            padded_ids.append(tuple(row + [pad_id] * fill))
            masks.append(tuple([1] * len(row) + [0] * fill))
    return EncodedBatch(tuple(padded_ids), tuple(masks))


def _encode_one(
    manager: "TokenizerManager",
    text: str,
    encoding: EncodingConfig,
) -> list[int]:
    ids = list(
        manager.tokenizer.encode(
            text,
            add_special_tokens=encoding.add_special_tokens,
        )
    )
    if encoding.truncation is not TruncationStrategy.NONE:
        ids = _truncate(ids, encoding.max_length, manager.tokenizer.truncation_side)
    for token_id in ids:
        manager.validate_token_id(token_id)
    return ids


def encode_prompt(
    manager: "TokenizerManager",
    text: str,
    encoding: EncodingConfig | None = None,
    budget: ContextBudget | None = None,
) -> EncodedPrompt:
    """Encode one prompt, applying truncation, padding and the context budget.

    A prompt that encodes to zero tokens is rejected, because a model cannot
    continue from nothing. Padding a single sequence only matters for
    ``MAX_LENGTH``; the default leaves the sequence unpadded.
    """
    text = _check_text(text)
    encoding = encoding or EncodingConfig()
    ids = _encode_one(manager, text, encoding)
    if not ids:
        raise ValueError("Prompt encodes to zero tokens")
    if budget is not None:
        budget.remaining_capacity(len(ids))
    batch = _pad_rows(manager, [ids], encoding)
    return EncodedPrompt(batch.input_ids[0], batch.attention_mask[0])


def encode_batch(
    manager: "TokenizerManager",
    texts: list[str] | tuple[str, ...],
    encoding: EncodingConfig | None = None,
    budget: ContextBudget | None = None,
) -> EncodedBatch:
    """Encode several prompts into one padded, mask-aligned batch."""
    if isinstance(texts, (str, bytes)) or not hasattr(texts, "__iter__"):
        raise TypeError("texts must be a sequence of strings")
    texts = [_check_text(text) for text in texts]
    if not texts:
        raise ValueError("texts must contain at least one prompt")
    encoding = encoding or EncodingConfig()
    rows = [_encode_one(manager, text, encoding) for text in texts]
    for row in rows:
        if not row:
            raise ValueError("A prompt in the batch encodes to zero tokens")
        if budget is not None:
            budget.remaining_capacity(len(row))
    return _pad_rows(manager, rows, encoding)


def decode_tokens(
    manager: "TokenizerManager",
    token_ids: object,
    *,
    skip_special_tokens: bool = False,
) -> str:
    """Decode a complete sequence. Spaces are never rewritten on decode."""
    ids = _check_token_ids(manager, token_ids)
    return manager.tokenizer.decode(
        ids,
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )


class IncrementalDecoder:
    """Emit text as tokens arrive without splitting a character.

    Byte-level tokenizers can split one character across several tokens. A
    delta that ends in U+FFFD is held back until the next token completes the
    character. Concatenating every ``push`` result plus ``finish`` equals
    ``decode_tokens`` over the full sequence.
    """

    def __init__(
        self,
        manager: "TokenizerManager",
        *,
        skip_special_tokens: bool = True,
    ) -> None:
        self._manager = manager
        self._skip_special_tokens = skip_special_tokens
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def _decode(self, start: int, end: int) -> str:
        return decode_tokens(
            self._manager,
            self._ids[start:end],
            skip_special_tokens=self._skip_special_tokens,
        )

    def push(self, token_id: int) -> str:
        """Add one token and return the newly stable text (possibly empty)."""
        _check_token_ids(self._manager, [token_id])
        self._ids.append(token_id)
        previous = self._decode(self._prefix_offset, self._read_offset)
        current = self._decode(self._prefix_offset, len(self._ids))
        if len(current) > len(previous) and not current.endswith(REPLACEMENT_CHARACTER):
            delta = current[len(previous) :]
            self._prefix_offset = self._read_offset
            self._read_offset = len(self._ids)
            return delta
        return ""

    def finish(self) -> str:
        """Flush text held back at the end, including any unfinished character."""
        previous = self._decode(self._prefix_offset, self._read_offset)
        current = self._decode(self._prefix_offset, len(self._ids))
        self._prefix_offset = self._read_offset = len(self._ids)
        return current[len(previous) :]
