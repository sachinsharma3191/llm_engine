"""Model execution: cached prefill and decode, plus the full-recompute oracle."""

from .decode import decode_step
from .forward import forward_cached, forward_reference, positions_from_mask
from .prefill import PrefillResult, prefill

__all__ = [
    "PrefillResult",
    "decode_step",
    "forward_cached",
    "forward_reference",
    "positions_from_mask",
    "prefill",
]
