"""Physical block accounting: free, active (pinned) and cached (reclaimable).

The allocator holds no tensors. It decides which block IDs are free, which are
pinned by a sequence (refcount > 0), and which are cached by the prefix index
with no pins and may be evicted under pressure.

Reservation is all-or-nothing: if ``reserve`` cannot satisfy the request, no
state changes.
"""

from collections.abc import Callable

from .eviction import LRUOrder


class OutOfBlocks(RuntimeError):
    """Raised when a reservation cannot be satisfied even after eviction."""


class BlockAllocator:

    def __init__(
        self,
        num_blocks: int,
        on_evict: Callable[[int], None] | None = None,
    ) -> None:
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("num_blocks must be a positive integer")
        self._num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        self._refcount = [0] * num_blocks
        self._indexed = [False] * num_blocks
        self._reclaimable = LRUOrder()
        self._on_evict = on_evict
        self.evictions = 0

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    def available(self) -> int:
        """Blocks that a reservation could obtain, counting evictable ones."""
        return len(self._free) + len(self._reclaimable)

    def refcount(self, block: int) -> int:
        self._check_block(block)
        return self._refcount[block]

    def is_indexed(self, block: int) -> bool:
        self._check_block(block)
        return self._indexed[block]

    def counts(self) -> dict[str, int]:
        active = sum(1 for count in self._refcount if count > 0)
        return {
            "total": self._num_blocks,
            "free": len(self._free),
            "active": active,
            "cached": len(self._reclaimable),
        }

    def reserve(self, count: int) -> list[int]:
        """Pin ``count`` blocks, evicting unpinned cached blocks if needed."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        if count > self.available():
            raise OutOfBlocks(
                f"Requested {count} blocks but only {self.available()} are available"
            )
        blocks = []
        for _ in range(count):
            block = self._free.pop() if self._free else self._evict_one()
            self._refcount[block] = 1
            blocks.append(block)
        return blocks

    def retain(self, block: int) -> None:
        """Add a pin to an allocated block (for example a prefix-cache hit)."""
        self._check_block(block)
        if self._refcount[block] == 0:
            if not self._indexed[block]:
                raise ValueError(f"Block {block} is free and cannot be retained")
            self._reclaimable.remove(block)
        self._refcount[block] += 1

    def release(self, block: int) -> None:
        """Remove one pin. An indexed block becomes cached; any other becomes free."""
        self._check_block(block)
        if self._refcount[block] == 0:
            raise ValueError(f"Block {block} is not pinned")
        self._refcount[block] -= 1
        if self._refcount[block] == 0:
            if self._indexed[block]:
                self._reclaimable.add(block)
            else:
                self._free.append(block)

    def mark_indexed(self, block: int) -> None:
        """Record that the prefix index refers to ``block``. It must be pinned."""
        self._check_block(block)
        if self._refcount[block] == 0:
            raise ValueError("Only pinned blocks can be indexed")
        self._indexed[block] = True

    def drop_index(self, block: int) -> None:
        """Forget the index entry. An unpinned block is freed right away."""
        self._check_block(block)
        if not self._indexed[block]:
            return
        self._indexed[block] = False
        if self._refcount[block] == 0:
            self._reclaimable.remove(block)
            self._free.append(block)

    def _evict_one(self) -> int:
        block = self._reclaimable.pop_oldest()
        self._indexed[block] = False
        self.evictions += 1
        if self._on_evict is not None:
            self._on_evict(block)
        return block

    def _check_block(self, block: int) -> None:
        if type(block) is not int or not 0 <= block < self._num_blocks:
            raise ValueError(f"Invalid block ID {block!r}")

    def check_invariants(self) -> None:
        """Every block is in exactly one state and the counts add up."""
        free = set(self._free)
        if len(free) != len(self._free):
            raise AssertionError("Duplicate block in free list")
        for block in range(self._num_blocks):
            pinned = self._refcount[block] > 0
            reclaimable = block in self._reclaimable
            in_free = block in free
            if pinned + reclaimable + in_free != 1:
                raise AssertionError(
                    f"Block {block} is in {pinned + reclaimable + in_free} states"
                )
            if reclaimable and not self._indexed[block]:
                raise AssertionError(f"Reclaimable block {block} is not indexed")
            if in_free and self._indexed[block]:
                raise AssertionError(f"Free block {block} is still indexed")
