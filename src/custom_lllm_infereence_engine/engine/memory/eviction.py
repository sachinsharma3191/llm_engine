"""Least-recently-used ordering for reclaimable (unpinned, cached) blocks."""

from collections import OrderedDict


class LRUOrder:
    """Blocks that can be reclaimed, oldest first. Holds IDs only."""

    def __init__(self) -> None:
        self._order: OrderedDict[int, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, block: int) -> bool:
        return block in self._order

    def add(self, block: int) -> None:
        """Mark ``block`` as the most recently used reclaimable block."""
        if block in self._order:
            raise ValueError(f"Block {block} is already reclaimable")
        self._order[block] = None

    def remove(self, block: int) -> None:
        """Take ``block`` out of the order, for example when it is pinned again."""
        del self._order[block]

    def pop_oldest(self) -> int:
        block, _ = self._order.popitem(last=False)
        return block
