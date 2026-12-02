"""Lifecycle states and the readiness and liveness rules derived from them."""

from enum import StrEnum


class HealthState(StrEnum):
    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"


def readiness(
    state: HealthState, *, queue_depth: int, max_waiting: int
) -> tuple[bool, list[str]]:
    """Ready only when accepting work and the queue has room. Returns (ready, reasons)."""
    reasons = []
    if state is not HealthState.READY:
        reasons.append(f"state={state.value}")
    if queue_depth >= max_waiting:
        reasons.append("queue_saturated")
    return (not reasons), reasons


def liveness(
    *, has_work: bool, last_progress: float, now: float, stall_seconds: float
) -> tuple[bool, str | None]:
    """Live unless work is pending and no iteration has completed for ``stall_seconds``."""
    if has_work and now - last_progress > stall_seconds:
        return False, "stalled"
    return True, None
