"""Temperature scaling of logits."""

import torch


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits by a strictly positive temperature. Greedy use skips this."""
    if not temperature > 0:
        raise ValueError("temperature must be greater than zero for scaling")
    return logits / temperature
