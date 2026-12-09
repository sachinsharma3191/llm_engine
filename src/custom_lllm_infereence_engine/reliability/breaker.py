"""Circuit breaker for the local engine: stop admitting work while it keeps failing.

Closed: work is admitted. Consecutive failed generations reach the threshold, so the
breaker opens. Open: work is refused until the cooldown has passed. Half-open: exactly
one probe request is admitted. A successful probe closes the breaker; a failed probe
opens it again for another cooldown.

A request that ends without telling us about the engine (cancelled, timed out) is
neutral: it neither opens nor closes the breaker, but it does release a half-open probe.
"""

from dataclasses import dataclass
from enum import StrEnum


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 3
    cooldown_seconds: float = 10.0

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must not be negative")


class CircuitBreaker:

    def __init__(self, clock, config: BreakerConfig | None = None, on_transition=None):
        self._clock = clock
        self._config = config or BreakerConfig()
        self._on_transition = on_transition
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        return self._state

    def allow(self) -> bool:
        """Decide whether a new request may be admitted. Reserves the probe slot when half-open."""
        if self._state is BreakerState.CLOSED:
            return True
        if self._state is BreakerState.OPEN:
            if self._clock() - self._opened_at < self._config.cooldown_seconds:
                return False
            self._move(BreakerState.HALF_OPEN)
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        self._probe_in_flight = False
        self._failures = 0
        if self._state is not BreakerState.CLOSED:
            self._move(BreakerState.CLOSED)

    def record_failure(self) -> None:
        self._probe_in_flight = False
        if self._state is BreakerState.HALF_OPEN:
            self._open()
            return
        self._failures += 1
        if self._state is BreakerState.CLOSED and self._failures >= self._config.failure_threshold:
            self._open()

    def record_neutral(self) -> None:
        """An outcome that says nothing about the engine. Only frees a half-open probe."""
        self._probe_in_flight = False

    def _open(self) -> None:
        self._opened_at = self._clock()
        self._failures = 0
        self._move(BreakerState.OPEN)

    def _move(self, state: BreakerState) -> None:
        if state is self._state:
            return
        self._state = state
        if state is BreakerState.CLOSED:
            self._opened_at = None
        if self._on_transition is not None:
            self._on_transition(state)
