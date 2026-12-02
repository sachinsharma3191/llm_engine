"""Discovery and policy resolution for special tokens."""

from dataclasses import dataclass
from enum import StrEnum

from transformers import PreTrainedTokenizerBase

from .tokenizer_config import (
    EOSDefinition,
    FrozenEOSDefinition,
    PaddingTokenPolicy,
    TokenizerConfig,
    _integer,
    normalize_eos,
)
from .vocabulary import VocabularyManager


class EOSSource(StrEnum):
    ENGINE = "engine"
    GENERATION = "generation"
    MODEL = "model"
    TOKENIZER = "tokenizer"


@dataclass(frozen=True, slots=True)
class SpecialToken:
    token: str
    token_id: int


@dataclass(frozen=True, slots=True)
class SpecialTokenInfo:
    bos: SpecialToken | None
    eos: SpecialToken | None
    pad: SpecialToken | None
    unk: SpecialToken | None
    sep: SpecialToken | None
    cls: SpecialToken | None
    mask: SpecialToken | None
    additional_special_tokens: tuple[SpecialToken, ...]
    all_special_tokens: tuple[SpecialToken, ...]
    all_special_token_ids: frozenset[int]
    eos_token_ids: frozenset[int]
    eos_source: EOSSource | None
    eos_definitions: tuple[tuple[EOSSource, FrozenEOSDefinition], ...]
    eos_conflicts: tuple[EOSSource, ...]
    effective_pad: SpecialToken | None
    padding_policy: PaddingTokenPolicy
    reused_eos_as_pad: bool

    @property
    def bos_token(self) -> str | None:
        return self.bos.token if self.bos is not None else None

    @property
    def bos_token_id(self) -> int | None:
        return self.bos.token_id if self.bos is not None else None

    @property
    def unk_token(self) -> str | None:
        return self.unk.token if self.unk is not None else None

    @property
    def unk_token_id(self) -> int | None:
        return self.unk.token_id if self.unk is not None else None

    @property
    def additional_special_token_ids(self) -> tuple[int, ...]:
        return tuple(token.token_id for token in self.additional_special_tokens)

    @property
    def padding_available(self) -> bool:
        return self.effective_pad is not None

    @property
    def pad_is_eos(self) -> bool:
        """Shared IDs require position-aware attention masks to preserve real EOS."""
        return self.effective_pad is not None and (
            (self.eos is not None and self.effective_pad.token_id == self.eos.token_id)
            or self.effective_pad.token_id in self.eos_token_ids
        )


class SpecialTokenManager:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        vocabulary: VocabularyManager,
        config: TokenizerConfig,
        *,
        model_eos: EOSDefinition = None,
        generation_eos: EOSDefinition = None,
        model_output_vocab_size: int | None = None,
    ) -> None:
        if model_output_vocab_size is not None:
            _integer("model_output_vocab_size", model_output_vocab_size, 1)

        def validate(token_id: int) -> None:
            vocabulary.validate_token_id(token_id)
            if (
                model_output_vocab_size is not None
                and token_id >= model_output_vocab_size
            ):
                raise ValueError(
                    f"Special token ID {token_id} exceeds model output vocabulary dimension {model_output_vocab_size}"
                )

        def discover(token: str | None, token_id: int | None) -> SpecialToken | None:
            if token is None and token_id is None:
                return None
            if token is None or token_id is None:
                raise ValueError(
                    f"Incomplete special token metadata: {token!r}, {token_id!r}"
                )
            validate(token_id)
            if vocabulary.token_to_id(token) != token_id:
                raise ValueError(
                    f"Inconsistent special token ID for {token!r}: {token_id}"
                )
            return SpecialToken(token, token_id)

        roles = {
            role: discover(
                getattr(tokenizer, f"{role}_token"),
                getattr(tokenizer, f"{role}_token_id"),
            )
            for role in ("bos", "eos", "pad", "unk", "sep", "cls", "mask")
        }

        def discover_many(
            tokens: list[str], ids: list[int]
        ) -> tuple[SpecialToken, ...]:
            result = []
            for token, token_id in zip(tokens, ids, strict=True):
                special = discover(token, token_id)
                if special is None:
                    raise ValueError("Missing token in special token collection")
                result.append(special)
            return tuple(result)

        additional_tokens = discover_many(
            tokenizer.extra_special_tokens, tokenizer.extra_special_tokens_ids
        )
        all_tokens = discover_many(
            tokenizer.all_special_tokens, tokenizer.all_special_ids
        )
        eos = roles["eos"]
        definitions = (
            (EOSSource.ENGINE, config.eos_override),
            (EOSSource.GENERATION, generation_eos),
            (EOSSource.MODEL, model_eos),
            (EOSSource.TOKENIZER, eos.token_id if eos is not None else None),
        )
        normalized = []
        for source, definition in definitions:
            ids = normalize_eos(definition)
            if ids is not None:
                for token_id in ids:
                    validate(token_id)
                normalized.append((source, ids))
        selected_source, eos_ids = next(iter(normalized), (None, frozenset()))
        effective_pad, reused = self._resolve_padding(
            config, roles["pad"], eos, eos_ids, vocabulary
        )
        if effective_pad is not None:
            validate(effective_pad.token_id)
        self.info = SpecialTokenInfo(
            **roles,
            additional_special_tokens=additional_tokens,
            all_special_tokens=all_tokens,
            all_special_token_ids=frozenset(
                token.token_id
                for token in (*all_tokens, *additional_tokens, *roles.values())
                if token is not None
            ),
            eos_token_ids=eos_ids,
            eos_source=selected_source,
            eos_definitions=tuple(
                (source, tuple(value) if isinstance(value, list) else value)
                for source, value in definitions
            ),
            eos_conflicts=tuple(
                source for source, ids in normalized[1:] if ids != eos_ids
            ),
            effective_pad=effective_pad,
            padding_policy=config.padding_token_policy,
            reused_eos_as_pad=reused,
        )

    @staticmethod
    def _resolve_padding(
        config: TokenizerConfig,
        pad: SpecialToken | None,
        eos: SpecialToken | None,
        eos_ids: frozenset[int],
        vocabulary: VocabularyManager,
    ) -> tuple[SpecialToken | None, bool]:
        policy = config.padding_token_policy
        selected = config.pad_eos_token_id
        if (
            selected is not None
            and selected not in eos_ids
            and (eos is None or selected != eos.token_id)
        ):
            raise ValueError(
                "pad_eos_token_id must identify a configured or tokenizer EOS"
            )
        if policy is PaddingTokenPolicy.DISABLED:
            return None, False
        if pad is not None or policy is PaddingTokenPolicy.REQUIRE_EXISTING:
            return pad, False
        if selected is not None:
            return SpecialToken(vocabulary.id_to_token(selected), selected), True
        candidates = eos_ids | ({eos.token_id} if eos is not None else set())
        if len(candidates) > 1:
            raise ValueError(
                "Multiple EOS candidates for padding; set pad_eos_token_id explicitly"
            )
        if eos is None:
            raise ValueError(
                "USE_EOS_AS_PAD requires a tokenizer EOS or explicit pad_eos_token_id"
            )
        return eos, True

    def validate_padding_available(self) -> None:
        if not self.info.padding_available:
            raise ValueError(
                f"Padding unavailable under policy {self.info.padding_policy}"
            )

    def is_special(self, token_id: int) -> bool:
        return type(token_id) is int and token_id in self.info.all_special_token_ids

    def is_eos(self, token_id: int) -> bool:
        return type(token_id) is int and token_id in self.info.eos_token_ids
