"""Leases and ownership for in-flight handoffs.

A handoff is owned by the prefill side until the decode side acknowledges it,
and by the decode side afterwards. Each unacknowledged transfer holds a lease.
If the lease expires first, the prefill copy is freed and the request fails.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic


class Owner(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"
    RELEASED = "released"


class LeaseExpired(RuntimeError):
    pass


@dataclass
class Lease:
    request_id: str
    owner: Owner
    expires_at: float


class HandoffCoordinator:

    def __init__(
        self, *, ttl_seconds: float = 30.0, clock: Callable[[], float] = monotonic
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = ttl_seconds
        self._clock = clock
        self._leases: dict[str, Lease] = {}
        self._terminal: set[str] = set()

    def grant(self, request_id: str) -> Lease:
        if request_id in self._leases or request_id in self._terminal:
            raise ValueError(f"request {request_id} already has a handoff")
        lease = Lease(request_id, Owner.PREFILL, self._clock() + self._ttl)
        self._leases[request_id] = lease
        return lease

    def owner(self, request_id: str) -> Owner:
        return (
            self._leases[request_id].owner
            if request_id in self._leases
            else Owner.RELEASED
        )

    def transfer(self, request_id: str) -> None:
        """The decode side acknowledged the packet. The lease is now the decode side's."""
        lease = self._live(request_id)
        if lease.owner is not Owner.PREFILL:
            raise RuntimeError(f"{request_id} is not owned by prefill")
        lease.owner = Owner.DECODE

    def claim(self, request_id: str) -> None:
        """Decode checks its lease before starting work. An expired lease must not run."""
        self._live(request_id)

    def release(self, request_id: str) -> None:
        self._leases.pop(request_id, None)

    def expire_due(self) -> list[tuple[str, Owner]]:
        """Drop leases past their deadline and report who held them."""
        now = self._clock()
        expired = [
            (rid, lease.owner)
            for rid, lease in self._leases.items()
            if lease.expires_at <= now
        ]
        for rid, _ in expired:
            del self._leases[rid]
        return expired

    def record_terminal(self, request_id: str) -> None:
        """Exactly one terminal event per request. A second one is a bug, so raise."""
        if request_id in self._terminal:
            raise RuntimeError(f"second terminal event for {request_id}")
        self._terminal.add(request_id)
        self._leases.pop(request_id, None)

    def _live(self, request_id: str) -> Lease:
        lease = self._leases.get(request_id)
        if lease is None:
            raise LeaseExpired(f"no live lease for {request_id}")
        if lease.expires_at <= self._clock():
            del self._leases[request_id]
            raise LeaseExpired(f"lease for {request_id} expired")
        return lease
