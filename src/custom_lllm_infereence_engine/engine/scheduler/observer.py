"""Hooks the scheduler calls at its measurement points.

The engine does not depend on metrics. The default observer does nothing; the serving
layer passes an observer that records into the metrics registry.
"""


class SchedulerObserver:
    """Base observer. Every hook is a no-op so an unobserved scheduler costs nothing."""

    def tokenized(self, seconds: float, tokens: int) -> None:
        """A prompt was encoded at submission."""

    def forward(
        self,
        *,
        seconds: float,
        rows: int,
        prefill_tokens: int,
        decode_tokens: int,
    ) -> None:
        """One batched model forward finished. Prefill tokens are prompt tokens; decode tokens are one per sequence."""

    def preempted(self) -> None:
        """A running sequence was evicted to free KV blocks."""
