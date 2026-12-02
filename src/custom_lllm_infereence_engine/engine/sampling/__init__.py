"""Next-token selection: greedy, temperature, top-k and top-p."""

from .sampler import make_generator, select_next_token, validate_sampling

__all__ = ["make_generator", "select_next_token", "validate_sampling"]
