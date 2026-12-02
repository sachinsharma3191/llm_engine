"""Per-step token planning: decodes first, then chunked prefill in arrival order.

The planner is pure, so fairness and budget rules can be tested without a model.
Every step gives each decoding row one token. Prefill rows share the remaining
budget in arrival order, each capped at the chunk size. The oldest prefill row
always gets at least one token, so a long prompt cannot be starved by a
stream of short ones.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PlanRow:
    index: int
    arrival: int
    pending: int


def plan_step(
    rows: Sequence[PlanRow],
    *,
    token_budget: int,
    chunk_size: int,
) -> list[tuple[int, int]]:
    """Return ``(index, tokens)`` pairs for this step, in arrival order."""
    if token_budget < 1 or chunk_size < 1:
        raise ValueError("token_budget and chunk_size must be positive")
    ordered = sorted(rows, key=lambda row: row.arrival)
    plan: list[tuple[int, int]] = []
    decodes = [row for row in ordered if row.pending == 1]
    prefills = [row for row in ordered if row.pending > 1]

    remaining = token_budget
    for row in decodes:
        plan.append((row.index, 1))
        remaining -= 1

    scheduled = []
    for row in prefills:
        tokens = min(row.pending, chunk_size, max(remaining, 0))
        if tokens > 0:
            scheduled.append((row.index, tokens))
            remaining -= tokens
    if prefills and not scheduled:
        scheduled.append((prefills[0].index, 1))
    plan.extend(scheduled)
    return sorted(
        plan, key=lambda pair: next(r.arrival for r in ordered if r.index == pair[0])
    )
