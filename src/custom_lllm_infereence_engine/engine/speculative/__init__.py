"""Speculative decoding: greedy and stochastic verification behind a feature flag."""

from .decoder import (
    SpeculativeConfig,
    SpeculativeDecoder,
    SpeculativeResult,
    SpeculativeStats,
    speculative_for,
)
from .verify import filtered_probs, verify_greedy, verify_stochastic

__all__ = [
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeResult",
    "SpeculativeStats",
    "filtered_probs",
    "speculative_for",
    "verify_greedy",
    "verify_stochastic",
]
