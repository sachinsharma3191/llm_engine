"""Assigned token IDs and model vocabulary compatibility."""

from dataclasses import dataclass, replace

from transformers import PreTrainedTokenizerBase

from .tokenizer_config import _integer


@dataclass(frozen=True, slots=True)
class VocabularyInfo:
    base_vocab_size: int
    total_vocab_size: int
    added_token_count: int
    minimum_token_id: int
    maximum_token_id: int
    unique_token_id_count: int
    model_vocab_size: int | None = None

    @property
    def is_model_compatible(self) -> bool | None:
        if self.model_vocab_size is None:
            return None
        return self.maximum_token_id < self.model_vocab_size


class VocabularyManager:
    """Retain one vocabulary map for exact lookup, including aliases and UNK."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        vocabulary = tokenizer.get_vocab()
        if not vocabulary:
            raise ValueError("Tokenizer vocabulary is empty")
        for token, token_id in vocabulary.items():
            if not isinstance(token, str) or not token:
                raise ValueError(f"Invalid vocabulary token: {token!r}")
            _integer("Vocabulary token ID", token_id)
        self._tokenizer = tokenizer
        self._vocabulary = vocabulary
        self._valid_token_ids = frozenset(vocabulary.values())
        self._info = VocabularyInfo(
            base_vocab_size=tokenizer.vocab_size,
            total_vocab_size=len(tokenizer),
            added_token_count=len(tokenizer.get_added_vocab()),
            minimum_token_id=min(self._valid_token_ids),
            maximum_token_id=max(self._valid_token_ids),
            unique_token_id_count=len(self._valid_token_ids),
        )

    @property
    def valid_token_ids(self) -> frozenset[int]:
        return self._valid_token_ids

    def get_vocabulary_info(
        self, model_vocab_size: int | None = None
    ) -> VocabularyInfo:
        if model_vocab_size is None:
            return self._info
        _integer("model_vocab_size", model_vocab_size, 1)
        return replace(self._info, model_vocab_size=model_vocab_size)

    def is_valid_token_id(self, token_id: int) -> bool:
        return type(token_id) is int and token_id in self._valid_token_ids

    def validate_token_id(self, token_id: int) -> None:
        if not self.is_valid_token_id(token_id):
            raise ValueError(f"Invalid tokenizer token ID: {token_id!r}")

    def validate_model_vocabulary(self, model_vocab_size: int) -> None:
        _integer("model_vocab_size", model_vocab_size, 1)
        if self._info.maximum_token_id >= model_vocab_size:
            raise ValueError(
                f"Maximum tokenizer token ID {self._info.maximum_token_id} "
                f"exceeds model vocabulary dimension {model_vocab_size}"
            )

    def token_to_id(self, token: str) -> int:
        if not isinstance(token, str):
            raise TypeError("Token must be a string")
        try:
            return self._vocabulary[token]
        except KeyError as exc:
            raise ValueError(f"Unknown token: {token!r}") from exc

    def id_to_token(self, token_id: int) -> str:
        self.validate_token_id(token_id)
        token = self._tokenizer.convert_ids_to_tokens(token_id)
        if not isinstance(token, str):
            raise ValueError(f"Cannot resolve token ID: {token_id}")
        return token
