"""Load one Hugging Face tokenizer and coordinate its metadata."""

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from . import generation
from .generation import EncodedBatch, EncodedPrompt, IncrementalDecoder
from .special_tokens import SpecialTokenInfo, SpecialTokenManager
from .tokenizer_config import (
    ContextBudget,
    EncodingConfig,
    EOSDefinition,
    TokenizerConfig,
)
from .vocabulary import VocabularyInfo, VocabularyManager


class TokenizerManager:
    def __init__(
        self,
        config: TokenizerConfig,
        *,
        model_vocab_size: int | None = None,
        model_output_vocab_size: int | None = None,
        model_eos: EOSDefinition = None,
        generation_eos: EOSDefinition = None,
    ) -> None:
        if not isinstance(config, TokenizerConfig):
            raise TypeError("config must be a TokenizerConfig")

        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            revision=config.revision,
            use_fast=config.use_fast,
            trust_remote_code=config.trust_remote_code,
            local_files_only=config.local_files_only,
            cache_dir=config.cache_dir,
        )
        if config.padding_side is not None:
            tokenizer.padding_side = config.padding_side
        if config.truncation_side is not None:
            tokenizer.truncation_side = config.truncation_side

        vocabulary = VocabularyManager(tokenizer)
        if model_vocab_size is not None:
            vocabulary.validate_model_vocabulary(model_vocab_size)
        specials = SpecialTokenManager(
            tokenizer,
            vocabulary,
            config,
            model_eos=model_eos,
            generation_eos=generation_eos,
            model_output_vocab_size=model_output_vocab_size,
        )
        self._config = config
        self._tokenizer = tokenizer
        self._vocabulary = vocabulary
        self._specials = specials
        self._vocabulary_info = vocabulary.get_vocabulary_info(model_vocab_size)

    @property
    def config(self) -> TokenizerConfig:
        return self._config

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """Integration escape hatch. Treat backend settings and vocabulary as read-only.

        External mutation can invalidate cached metadata and affect other callers.
        """
        return self._tokenizer

    @property
    def tokenizer_type(self) -> type[PreTrainedTokenizerBase]:
        return type(self._tokenizer)

    @property
    def is_fast(self) -> bool:
        return self._tokenizer.is_fast

    @property
    def vocabulary_info(self) -> VocabularyInfo:
        return self._vocabulary_info

    @property
    def vocabulary_size(self) -> int:
        return self.vocabulary_info.total_vocab_size

    @property
    def special_token_info(self) -> SpecialTokenInfo:
        return self._specials.info

    @property
    def valid_token_ids(self) -> frozenset[int]:
        return self._vocabulary.valid_token_ids

    def token_to_id(self, token: str) -> int:
        return self._vocabulary.token_to_id(token)

    def id_to_token(self, token_id: int) -> str:
        return self._vocabulary.id_to_token(token_id)

    def is_valid_token_id(self, token_id: int) -> bool:
        return self._vocabulary.is_valid_token_id(token_id)

    def validate_token_id(self, token_id: int) -> None:
        self._vocabulary.validate_token_id(token_id)

    def validate_model_vocabulary(self, model_vocab_size: int) -> None:
        self._vocabulary.validate_model_vocabulary(model_vocab_size)

    def is_special_token(self, token_id: int) -> bool:
        return self._specials.is_special(token_id)

    def is_eos_token(self, token_id: int) -> bool:
        return self._specials.is_eos(token_id)

    def validate_padding_available(self) -> None:
        self._specials.validate_padding_available()

    def encode(
        self,
        text: str,
        encoding: EncodingConfig | None = None,
        budget: ContextBudget | None = None,
    ) -> EncodedPrompt:
        return generation.encode_prompt(self, text, encoding, budget)

    def encode_batch(
        self,
        texts: list[str] | tuple[str, ...],
        encoding: EncodingConfig | None = None,
        budget: ContextBudget | None = None,
    ) -> EncodedBatch:
        return generation.encode_batch(self, texts, encoding, budget)

    def decode(self, token_ids, *, skip_special_tokens: bool = False) -> str:
        return generation.decode_tokens(
            self, token_ids, skip_special_tokens=skip_special_tokens
        )

    def incremental_decoder(
        self, *, skip_special_tokens: bool = True
    ) -> IncrementalDecoder:
        return IncrementalDecoder(self, skip_special_tokens=skip_special_tokens)
