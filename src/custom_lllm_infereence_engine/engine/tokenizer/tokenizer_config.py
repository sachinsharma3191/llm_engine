"""Immutable tokenizer and request configuration."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeAlias

from transformers.tokenization_utils_base import LARGE_INTEGER

FrozenEOSDefinition: TypeAlias = int | tuple[int, ...] | frozenset[int] | None
EOSDefinition: TypeAlias = FrozenEOSDefinition | list[int]


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _boolean_fields(config: object, *names: str) -> None:
    for name in names:
        if type(getattr(config, name)) is not bool:
            raise TypeError(f"{name} must be a boolean")


def _nonempty(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be nonempty and contain no NUL")


def normalize_eos(value: EOSDefinition) -> frozenset[int] | None:
    """Freeze EOS metadata. None is absent, and an empty collection disables EOS."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple, frozenset)):
        value = (value,)
    for token_id in value:
        _integer("EOS token ID", token_id)
    return frozenset(value)


class PaddingStrategy(StrEnum):
    NONE = "do_not_pad"
    LONGEST = "longest"
    MAX_LENGTH = "max_length"


class TruncationStrategy(StrEnum):
    NONE = "do_not_truncate"
    LONGEST_FIRST = "longest_first"


class PaddingTokenPolicy(StrEnum):
    REQUIRE_EXISTING = "require_existing"
    USE_EOS_AS_PAD = "use_eos_as_pad"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    model_id: str | Path
    revision: str | None = None
    use_fast: bool = True
    trust_remote_code: bool = False
    local_files_only: bool = False
    cache_dir: str | Path | None = None
    padding_side: str | None = None
    truncation_side: str | None = None
    padding_token_policy: PaddingTokenPolicy = PaddingTokenPolicy.REQUIRE_EXISTING
    eos_override: EOSDefinition = None
    pad_eos_token_id: int | None = None

    def __post_init__(self) -> None:
        _nonempty(
            "model_id",
            str(self.model_id) if isinstance(self.model_id, Path) else self.model_id,
        )
        _boolean_fields(self, "use_fast", "trust_remote_code", "local_files_only")
        if self.revision is not None:
            _nonempty("revision", self.revision)
        if self.cache_dir is not None:
            _nonempty(
                "cache_dir",
                (
                    str(self.cache_dir)
                    if isinstance(self.cache_dir, Path)
                    else self.cache_dir
                ),
            )
            if Path(self.cache_dir).is_file():
                raise ValueError("cache_dir must be a directory")
        for name in ("padding_side", "truncation_side"):
            if getattr(self, name) not in (None, "left", "right"):
                raise ValueError(f"{name} must be left, right or None")
        if not isinstance(self.padding_token_policy, PaddingTokenPolicy):
            raise TypeError("Invalid padding token policy")
        if self.pad_eos_token_id is not None:
            _integer("pad_eos_token_id", self.pad_eos_token_id)
            if self.padding_token_policy is not PaddingTokenPolicy.USE_EOS_AS_PAD:
                raise ValueError("pad_eos_token_id requires USE_EOS_AS_PAD")
        normalize_eos(self.eos_override)
        if isinstance(self.eos_override, list):
            object.__setattr__(self, "eos_override", tuple(self.eos_override))


@dataclass(frozen=True, slots=True)
class EncodingConfig:
    add_special_tokens: bool = True
    padding: PaddingStrategy = PaddingStrategy.NONE
    truncation: TruncationStrategy = TruncationStrategy.NONE
    max_length: int | None = None
    return_attention_mask: bool = True

    def __post_init__(self) -> None:
        _boolean_fields(self, "add_special_tokens", "return_attention_mask")
        if self.max_length is not None:
            _integer("max_length", self.max_length, 1)
        if not isinstance(self.padding, PaddingStrategy):
            raise TypeError("Invalid padding strategy")
        if not isinstance(self.truncation, TruncationStrategy):
            raise TypeError("Invalid truncation strategy")
        if (
            self.padding is PaddingStrategy.MAX_LENGTH
            or self.truncation is not TruncationStrategy.NONE
        ):
            if self.max_length is None:
                raise ValueError("Explicit max_length is required")


@dataclass(frozen=True, slots=True)
class ContextBudget:
    model_context_limit: int
    engine_context_limit: int | None = None
    tokenizer_context_limit: int | None = None

    def __post_init__(self) -> None:
        _integer("model_context_limit", self.model_context_limit, 1)
        for name in ("engine_context_limit", "tokenizer_context_limit"):
            value = getattr(self, name)
            if value is not None:
                _integer(name, value, 1)
        if (
            self.tokenizer_context_limit is not None
            and self.tokenizer_context_limit >= LARGE_INTEGER
        ):
            object.__setattr__(self, "tokenizer_context_limit", None)

    @property
    def effective_context_limit(self) -> int:
        return min(
            limit
            for limit in (
                self.model_context_limit,
                self.engine_context_limit,
                self.tokenizer_context_limit,
            )
            if limit is not None
        )

    def remaining_capacity(self, input_tokens: int) -> int:
        self.validate(input_tokens, 0)
        return self.effective_context_limit - input_tokens

    def max_available_output_tokens(self, input_tokens: int) -> int:
        return self.remaining_capacity(input_tokens)

    def validate(self, input_tokens: int, max_new_tokens: int) -> None:
        _integer("input_tokens", input_tokens)
        _integer("max_new_tokens", max_new_tokens)
        if input_tokens + max_new_tokens > self.effective_context_limit:
            raise ValueError(
                f"Requested {input_tokens} input and {max_new_tokens} output tokens "
                f"exceed context limit {self.effective_context_limit}"
            )
