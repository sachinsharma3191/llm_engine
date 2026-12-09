"""Service-level objectives, error budgets and burn rates computed from real outcomes.

Two SLIs are measured per request:

- Availability: a request is *eligible* when the engine accepted it and it reached a
  terminal outcome of completed, failed or timed out. Cancelled requests are excluded
  because the client chose to stop them. A request is *good* unless it failed or timed out.
  Requests refused at admission (queue full, breaker open, draining) are load shedding.
  They are counted separately and do not enter the availability SLI.
- Latency: among completed requests, a request is *good* when its end-to-end latency is at
  or below the threshold.

Burn rate is the observed bad-event fraction divided by the allowed bad-event fraction
(1 - target). A burn rate of 1 spends the budget exactly over the SLO window. Burn rates
are only reported once a window has at least ``min_events`` eligible events, so a quiet
service does not page on one bad request.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SLOPolicy:
    availability_target: float = 0.99
    latency_threshold_seconds: float = 1.0
    latency_target: float = 0.95
    min_events: int = 20

    def __post_init__(self) -> None:
        for name, value in (
            ("availability_target", self.availability_target),
            ("latency_target", self.latency_target),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1, exclusive")
        if self.latency_threshold_seconds <= 0:
            raise ValueError("latency_threshold_seconds must be positive")
        if self.min_events < 1:
            raise ValueError("min_events must be at least 1")

    @property
    def availability_allowed(self) -> float:
        return 1.0 - self.availability_target

    @property
    def latency_allowed(self) -> float:
        return 1.0 - self.latency_target


def burn_rate(bad: int, total: int, allowed_fraction: float, min_events: int) -> float | None:
    """Observed bad fraction over the allowed bad fraction. None when there is too little data."""
    if total < min_events:
        return None
    return (bad / total) / allowed_fraction


def budget_remaining(bad: int, total: int, allowed_fraction: float) -> float:
    """Share of the error budget left in the window: 1.0 untouched, 0.0 spent, below 0 overspent."""
    if total == 0:
        return 1.0
    return 1.0 - (bad / total) / allowed_fraction


@dataclass
class SLOAccounting:
    """Cumulative SLI counts for one service window, fed from terminal outcomes."""

    policy: SLOPolicy = field(default_factory=SLOPolicy)
    eligible: int = 0
    unavailable: int = 0
    latency_eligible: int = 0
    latency_slow: int = 0
    shed: int = 0
    cancelled: int = 0

    def record_outcome(self, outcome: str, latency_seconds: float | None = None) -> None:
        if outcome == "cancelled":
            self.cancelled += 1
            return
        if outcome == "rejected":
            self.shed += 1
            return
        if outcome not in {"completed", "failed", "timeout"}:
            raise ValueError(f"unknown outcome {outcome!r}")
        self.eligible += 1
        if outcome in {"failed", "timeout"}:
            self.unavailable += 1
        if outcome == "completed" and latency_seconds is not None:
            self.latency_eligible += 1
            if latency_seconds > self.policy.latency_threshold_seconds:
                self.latency_slow += 1

    def availability_burn(self) -> float | None:
        return burn_rate(
            self.unavailable,
            self.eligible,
            self.policy.availability_allowed,
            self.policy.min_events,
        )

    def latency_burn(self) -> float | None:
        return burn_rate(
            self.latency_slow,
            self.latency_eligible,
            self.policy.latency_allowed,
            self.policy.min_events,
        )

    def availability_budget_remaining(self) -> float:
        return budget_remaining(
            self.unavailable, self.eligible, self.policy.availability_allowed
        )

    def latency_budget_remaining(self) -> float:
        return budget_remaining(
            self.latency_slow, self.latency_eligible, self.policy.latency_allowed
        )

    def report(self) -> dict:
        """Counts, SLIs and burn rates for operator output. Unknown values are None, not 0."""
        availability = (
            None
            if self.eligible == 0
            else 1.0 - self.unavailable / self.eligible
        )
        return {
            "eligible": self.eligible,
            "unavailable": self.unavailable,
            "availability": availability,
            "availability_target": self.policy.availability_target,
            "availability_burn": self.availability_burn(),
            "availability_budget_remaining": self.availability_budget_remaining(),
            "latency_eligible": self.latency_eligible,
            "latency_slow": self.latency_slow,
            "latency_threshold_seconds": self.policy.latency_threshold_seconds,
            "latency_burn": self.latency_burn(),
            "latency_budget_remaining": self.latency_budget_remaining(),
            "shed": self.shed,
            "cancelled": self.cancelled,
        }
