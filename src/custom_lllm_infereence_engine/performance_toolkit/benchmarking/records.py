"""Per-request records. Every driver produces these; every metric is computed from them.

Times are seconds on one monotonic clock. ``arrival`` is the scheduled time for
open-loop load, so queueing delay is never hidden by a slow client (coordinated
omission). Latency metrics that a request cannot produce are None, never zero.
"""

from dataclasses import dataclass, field

OUTCOMES = frozenset(
    {"completed", "cancelled", "timeout", "failed", "overloaded", "aborted"}
)


@dataclass
class RequestRecord:
    request_id: str
    arrival: float
    outcome: str
    prompt_tokens: int = 0
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None
    queue_wait: float | None = None
    prefill: float | None = None
    decode: float | None = None

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")

    @property
    def generated_tokens(self) -> int:
        return len(self.token_times)

    def ttft(self) -> float | None:
        """Arrival to first token, as the client sees it."""
        return self.token_times[0] - self.arrival if self.token_times else None

    def tpot(self) -> float | None:
        """Mean time per output token after the first. Undefined for fewer than two tokens."""
        if len(self.token_times) < 2:
            return None
        return (self.token_times[-1] - self.token_times[0]) / (
            len(self.token_times) - 1
        )

    def itl(self) -> list[float]:
        """Every gap between consecutive tokens. Empty for fewer than two tokens."""
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]

    def e2e(self) -> float | None:
        return self.finish - self.arrival if self.finish is not None else None
