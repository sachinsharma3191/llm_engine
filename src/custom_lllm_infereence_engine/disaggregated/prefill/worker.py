"""Prefill side: process the prompt, sample the first token, hand over the KV."""

import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, PagedModelRunner
from custom_lllm_infereence_engine.engine.runtime.request import InferenceRequest
from custom_lllm_infereence_engine.engine.sampling import (
    make_generator,
    select_next_token,
    validate_sampling,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    ContextBudget,
    TokenizerManager,
    encode_prompt,
)

from ..kv_transport.packet import HandoffMetadata, encode_packet, tokenizer_identity


class PrefillWorker:

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: TokenizerManager,
        kv: KVCacheManager,
        *,
        model_key: str,
        context_limit: int | None = None,
    ) -> None:
        self._model = model.eval()
        self._tokenizer = tokenizer
        self._kv = kv
        self._runner = PagedModelRunner(model, kv)
        self._model_key = model_key
        self._tokenizer_id = tokenizer_identity(tokenizer)
        limit = context_limit or getattr(model.config, "max_position_embeddings")
        self._budget = ContextBudget(model_context_limit=limit)
        self._stop_ids = tokenizer.special_token_info.eos_token_ids

    @property
    def kv(self) -> KVCacheManager:
        return self._kv

    def prefill(
        self, request: InferenceRequest, *, seed: int | None = None
    ) -> tuple[bytes, bool]:
        """Run the prompt and return ``(packet, finished)``.

        ``finished`` is true when the first token already ends the request, so
        the decode side can answer without any more model work. The sequence
        stays open here until ownership moves on a successful transfer.
        """
        params = request.sampling_params
        validate_sampling(params)
        prompt = encode_prompt(self._tokenizer, request.prompt, budget=self._budget)
        self._budget.validate(len(prompt.input_ids), params.max_new_tokens)
        generator = make_generator(seed)
        logits = self._runner.prefill(request.request_id, list(prompt.input_ids))
        first = select_next_token(logits[0], params, generator)
        keys, values = self._kv.gather(request.request_id)
        metadata = HandoffMetadata(
            version=1,
            request_id=request.request_id,
            model_key=self._model_key,
            tokenizer_id=self._tokenizer_id,
            dtype=str(self._kv.spec.compute_dtype),
            num_layers=self._kv.spec.num_layers,
            num_kv_heads=self._kv.spec.num_kv_heads,
            head_dim=self._kv.spec.head_dim,
            prompt_tokens=tuple(prompt.input_ids),
            first_token=first,
            start_position=0,
            length=len(prompt.input_ids),
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            max_new_tokens=params.max_new_tokens,
            generator_state_hex=_generator_state(generator),
        )
        finished = first in self._stop_ids or params.max_new_tokens == 1
        return encode_packet(metadata, keys, values), finished

    def release(self, request_id: str) -> None:
        if self._kv.has_sequence(request_id):
            self._kv.release(request_id)


def _generator_state(generator: torch.Generator | None) -> str | None:
    if generator is None:
        return None
    return generator.get_state().numpy().tobytes().hex()
