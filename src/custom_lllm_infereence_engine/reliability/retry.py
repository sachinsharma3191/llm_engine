"""Retry boundary: only transient failures, only before any token reached the client."""


class TransientError(RuntimeError):
    """A failure that a retry may cure. Raise it from a model or transport seam."""


class RetryPolicy:

    def __init__(self, max_attempts: int = 2) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts

    @staticmethod
    def is_transient(error: str | None) -> bool:
        return bool(error) and error.startswith(f"{TransientError.__name__}:")

    def should_retry(
        self, *, error: str | None, attempt: int, tokens_emitted: int
    ) -> bool:
        """Retry only when the failure is transient, attempts remain, and nothing was streamed."""
        return (
            self.is_transient(error)
            and attempt < self.max_attempts
            and tokens_emitted == 0
        )
