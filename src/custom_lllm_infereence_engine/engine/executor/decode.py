"""Single-token decode: one new token extends the KV cache by one position."""

from typing import Any

import torch

from .forward import forward_cached


def decode_step(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: Any,
) -> tuple[torch.Tensor, Any]:
    """Feed one token per sequence and return its next-token logits and the cache.

    ``attention_mask`` must already include the new token, so its length is the
    cached length plus one.
    """
    if token_ids.dim() != 2 or token_ids.shape[1] != 1:
        raise ValueError("token_ids must have shape [batch, 1]")
    if attention_mask.shape[0] != token_ids.shape[0]:
        raise ValueError("attention_mask batch size must match token_ids")
    return forward_cached(model, token_ids, attention_mask, cache)
