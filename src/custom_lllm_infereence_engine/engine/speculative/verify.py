"""Acceptance rules for speculative decoding. Pure functions; randomness is injected.

Greedy verification accepts a draft token only when it equals the target's
argmax at that position. The output then equals target-only greedy decoding.

Stochastic verification is the standard accept-or-residual rule. A draft token
x ~ q is accepted with probability min(1, p(x)/q(x)). On rejection the emitted
token is drawn from the residual max(p - q, 0), normalised. The emitted token is
then distributed exactly as p. The random draws are injected so tests can
enumerate them and check the distribution exactly.
"""

from collections.abc import Callable, Sequence

import torch

from custom_lllm_infereence_engine.engine.sampling.temperature import apply_temperature
from custom_lllm_infereence_engine.engine.sampling.top_k import apply_top_k
from custom_lllm_infereence_engine.engine.sampling.top_p import apply_top_p


def filtered_probs(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> torch.Tensor:
    """The distribution a sampler would draw from: temperature, then top-k, then top-p."""
    values = logits.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    values = apply_temperature(values, temperature)
    values = apply_top_k(values, top_k)
    values = apply_top_p(values, top_p)
    return torch.softmax(values, dim=-1)


def verify_greedy(
    draft: Sequence[int], target_logits: torch.Tensor
) -> tuple[int, list[int]]:
    """Return (accepted, emitted). ``target_logits`` has one row per draft token plus a bonus row."""
    if target_logits.shape[0] != len(draft) + 1:
        raise ValueError("need one target row per draft token plus the bonus row")
    argmax = target_logits.reshape(target_logits.shape[0], -1).argmax(dim=-1).tolist()
    for index, token in enumerate(draft):
        if argmax[index] != token:
            return index, [*draft[:index], argmax[index]]
    return len(draft), [*draft, argmax[len(draft)]]


def verify_stochastic(
    draft: Sequence[int],
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    draw_uniform: Callable[[], float],
    draw_categorical: Callable[[torch.Tensor], int],
) -> tuple[int, list[int]]:
    """Accept-or-residual verification. Returns (accepted, emitted)."""
    count = len(draft)
    if draft_probs.shape[0] != count or target_probs.shape[0] != count + 1:
        raise ValueError(
            "probability rows must match the draft length (plus one bonus row)"
        )
    for index, token in enumerate(draft):
        q = float(draft_probs[index, token])
        p = float(target_probs[index, token])
        if q <= 0.0:
            raise ValueError(
                "draft token has zero draft probability; it cannot have been sampled"
            )
        if draw_uniform() < min(1.0, p / q):
            continue
        residual = torch.clamp(target_probs[index] - draft_probs[index], min=0.0)
        total = float(residual.sum())
        distribution = residual / total if total > 0.0 else target_probs[index]
        return index, [*draft[:index], draw_categorical(distribution)]
    return count, [*draft, draw_categorical(target_probs[count])]
