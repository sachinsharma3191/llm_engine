"""Distributed KV cache: staged. Requests for it raise instead of running."""

from custom_lllm_infereence_engine.distributed import UnsupportedModeError


def require() -> None:
    raise UnsupportedModeError(
        "distributed_cache is staged: see distributed.support_matrix()"
    )
