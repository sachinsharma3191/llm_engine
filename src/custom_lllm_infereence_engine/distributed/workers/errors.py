"""Rank-aware failure types. Each carries the rank that failed."""


class WorkerError(RuntimeError):
    def __init__(self, rank: int, message: str) -> None:
        super().__init__(f"rank {rank}: {message}")
        self.rank = rank


class WorkerTimeout(WorkerError):
    """A worker did not answer within the configured timeout."""


class WorkerCrashed(WorkerError):
    """A worker process exited while requests were outstanding."""


class WorkerUnavailable(WorkerError):
    """A worker that already failed was asked for more work."""
