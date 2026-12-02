"""Victim selection when the KV pool cannot satisfy a write.

The newest admitted sequence is preempted first. It has the least work to
redo, and the oldest requests keep making progress. Preemption releases the
victim's blocks. The victim later re-prefills its prompt plus everything it
already generated. Its sampling generator is kept, so no RNG state is reset.
"""

from collections.abc import Sequence


def choose_victim(candidates: Sequence, *, admitted_order) -> object | None:
    """Newest-admitted candidate, or None when there is none to preempt."""
    if not candidates:
        return None
    return max(candidates, key=admitted_order)
