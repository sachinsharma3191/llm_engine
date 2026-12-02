"""Run the model over a paged KV cache.

Attention itself is unchanged: each step gathers the sequence's blocks into a
dense cache, runs the model on the new tokens, and writes the new positions
back into their blocks. This is correct and portable but not zero-copy. A
block-indexed attention kernel is the place to remove the gather, and that is
deliberately left for a later, measured change.
"""

import torch
from transformers import DynamicCache

from custom_lllm_infereence_engine.engine.device_util import same_device
from custom_lllm_infereence_engine.engine.executor.forward import forward_cached

from .memory_manager import KVCacheManager


class PagedModelRunner:

    def __init__(self, model: torch.nn.Module, manager: KVCacheManager) -> None:
        model.eval()
        parameter = next(model.parameters())
        if parameter.dtype != manager.spec.compute_dtype:
            raise ValueError(
                f"Model dtype {parameter.dtype} does not match KV compute dtype "
                f"{manager.spec.compute_dtype}"
            )
        if not same_device(parameter.device, manager.device):
            raise ValueError(
                f"Model on {parameter.device} but KV cache on {manager.device}"
            )
        self.model = model
        self.manager = manager
        self.device = manager.device

    def prefill(self, seq_id: str, token_ids: list[int]) -> torch.Tensor:
        """Open ``seq_id`` (reusing any cached prefix) and return last-position logits.

        The caller owns the sequence and must release it, even on failure.
        """
        cached = self.manager.open(seq_id, token_ids)
        return self._step(seq_id, list(token_ids[cached:]))

    def decode(self, seq_id: str, token_id: int) -> torch.Tensor:
        return self._step(seq_id, [token_id])

    def _step(self, seq_id: str, new_tokens: list[int]) -> torch.Tensor:
        manager = self.manager
        manager.prepare(seq_id, len(new_tokens))
        past = self._past_cache(seq_id)
        cached = manager.length(seq_id)
        total = cached + len(new_tokens)
        ids = torch.tensor([new_tokens], device=self.device)
        mask = torch.ones(1, total, dtype=torch.long, device=self.device)
        logits, cache = forward_cached(self.model, ids, mask, past)
        keys, values = self._new_kv(cache, len(new_tokens))
        manager.commit(seq_id, new_tokens, keys, values)
        return logits

    def _past_cache(self, seq_id: str) -> DynamicCache | None:
        gathered = self.manager.gather(seq_id)
        if gathered is None:
            return None
        keys, values = gathered
        cache = DynamicCache()
        for layer in range(keys.shape[0]):
            cache.update(keys[layer].unsqueeze(0), values[layer].unsqueeze(0), layer)
        return cache

    def _new_kv(
        self, cache: DynamicCache, count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keys = []
        values = []
        for layer in cache.layers:
            keys.append(layer.keys[0, :, -count:, :])
            values.append(layer.values[0, :, -count:, :])
        return torch.stack(keys), torch.stack(values)
