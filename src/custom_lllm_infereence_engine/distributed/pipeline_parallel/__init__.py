"""Pipeline parallelism: staged. Requests for it raise instead of running."""

from custom_lllm_infereence_engine.distributed import UnsupportedModeError


def require() -> None:
    raise UnsupportedModeError(
        "pipeline_parallel is staged: see distributed.support_matrix()"
    )
