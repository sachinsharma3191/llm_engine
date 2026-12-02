"""Turn one position's logits into one token ID.

Sampling runs on the CPU in float32. That costs one vocabulary-sized host copy
per token, and it keeps seeded draws identical across CPU, CUDA and MPS, which
is the reason it exists. Moving filtering onto the device is a later
optimization that has to keep this property.
"""

import math

import torch

from custom_lllm_infereence_engine.engine.runtime.request import SamplingParams

from .temperature import apply_temperature
from .top_k import apply_top_k
from .top_p import apply_top_p


def validate_sampling(params: SamplingParams) -> None:
    """Reject invalid settings before any model work happens."""
    if type(params.temperature) not in (int, float) or not math.isfinite(
        params.temperature
    ):
        raise TypeError("temperature must be a finite number")
    if params.temperature < 0:
        raise ValueError("temperature must be zero (greedy) or positive")
    if type(params.top_k) is not int or params.top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if type(params.top_p) not in (int, float) or not 0 < params.top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(params.max_new_tokens) is not int or params.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")


def make_generator(seed: int | None) -> torch.Generator | None:
    """Create a request-local CPU generator. ``None`` means no seeded draws."""
    if seed is None:
        return None
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def select_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    generator: torch.Generator | None = None,
) -> int:
    """Return the next token ID for one sequence's last-position logits.

    ``temperature == 0`` is greedy argmax and ignores ``top_k``/``top_p``.
    Otherwise the request's generator, when given, is the only source of
    randomness, so the same seed and logits give the same token.
    """
    if logits.dim() != 1:
        logits = logits.reshape(-1)
    values = logits.detach().to(device="cpu", dtype=torch.float32)

    if params.temperature == 0:
        return int(torch.argmax(values).item())

    values = apply_temperature(values, params.temperature)
    values = apply_top_k(values, params.top_k)
    values = apply_top_p(values, params.top_p)
    probabilities = torch.softmax(values, dim=-1)
    if generator is None:
        return int(torch.multinomial(probabilities, 1).item())
    return int(torch.multinomial(probabilities, 1, generator=generator).item())
