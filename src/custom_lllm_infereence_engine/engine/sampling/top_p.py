"""Nucleus (top-p) logit filtering."""

import torch


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose probability mass reaches ``top_p``.

    The most probable token is always kept, so ``top_p`` never empties the
    distribution. ``1.0`` disables filtering.
    """
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if top_p == 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumulative > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    to_remove = torch.zeros_like(remove).scatter(-1, sorted_indices, remove)
    return logits.masked_fill(to_remove, float("-inf"))
