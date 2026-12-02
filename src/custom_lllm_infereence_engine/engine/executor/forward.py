"""Forward passes over a loaded causal LM.

Two paths share one contract, the last-position logits for each sequence:

* ``forward_cached`` runs the model with a KV cache, which is what prefill and
  decode use.
* ``forward_reference`` runs the full sequence with no cache. It is the
  numerical oracle for the cached path and is slower by design.

Both run under ``torch.inference_mode`` and require the model in eval mode.
"""

from typing import Any

import torch


def positions_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Position IDs that count only real tokens, so left padding does not shift them."""
    positions = attention_mask.long().cumsum(dim=-1) - 1
    return positions.clamp_min(0)


def _check_model(model: torch.nn.Module) -> None:
    if model.training:
        raise RuntimeError("Model must be in eval mode for inference")


def forward_cached(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    past_key_values: Any = None,
) -> tuple[torch.Tensor, Any]:
    """Run the model on ``input_ids``, extending ``past_key_values``.

    ``attention_mask`` covers the cached tokens plus ``input_ids``. Returns the
    last-position logits with shape ``[batch, vocab]`` and the updated cache.
    """
    _check_model(model)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions_from_mask(attention_mask)[:, -input_ids.shape[1] :],
            cache=past_key_values,
            use_cache=True,
        )
    return outputs.logits[:, -1, :], outputs.past_key_values


def forward_reference(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Run the full sequence without a cache and return last-position logits."""
    _check_model(model)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions_from_mask(attention_mask),
            use_cache=False,
        )
    return outputs.logits[:, -1, :]
