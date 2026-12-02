"""Prompt processing: one forward pass that fills the KV cache."""

from dataclasses import dataclass
from typing import Any

import torch

from .forward import forward_cached


@dataclass(frozen=True)
class PrefillResult:
    logits: torch.Tensor
    cache: Any


def prefill(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> PrefillResult:
    """Process a whole prompt and return its last-position logits and cache."""
    if input_ids.dim() != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must be a non-empty [batch, length] tensor")
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask must match input_ids in shape")
    logits, cache = forward_cached(model, input_ids, attention_mask, None)
    return PrefillResult(logits=logits, cache=cache)
