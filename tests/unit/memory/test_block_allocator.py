"""Block accounting, LRU eviction order, prefix keys and block tables (no tensors)."""

import pytest

from custom_lllm_infereence_engine.engine.memory import (
    BlockAllocator,
    BlockTable,
    OutOfBlocks,
    PrefixContext,
    PrefixIndex,
    block_keys,
)


class TestBlockAllocator:

    def test_reserve_is_all_or_nothing(self):
        allocator = BlockAllocator(3)
        allocator.reserve(2)
        before = allocator.counts()
        with pytest.raises(OutOfBlocks):
            allocator.reserve(2)
        assert allocator.counts() == before
        allocator.check_invariants()

    def test_indexed_release_becomes_reclaimable_and_is_evicted_lru(self):
        evicted = []
        allocator = BlockAllocator(2, on_evict=evicted.append)
        first, second = allocator.reserve(2)
        allocator.mark_indexed(first)
        allocator.mark_indexed(second)
        allocator.release(first)
        allocator.release(second)
        assert allocator.counts()["cached"] == 2
        (block,) = allocator.reserve(1)
        assert block == first and evicted == [first]
        assert allocator.evictions == 1
        allocator.check_invariants()

    def test_retain_pins_a_cached_block(self):
        allocator = BlockAllocator(1)
        (block,) = allocator.reserve(1)
        allocator.mark_indexed(block)
        allocator.release(block)
        allocator.retain(block)
        assert allocator.refcount(block) == 1
        with pytest.raises(OutOfBlocks):
            allocator.reserve(1)

    def test_unindexed_release_frees_immediately(self):
        allocator = BlockAllocator(1)
        (block,) = allocator.reserve(1)
        allocator.release(block)
        assert allocator.counts()["free"] == 1

    def test_invalid_operations_are_rejected(self):
        allocator = BlockAllocator(2)
        with pytest.raises(ValueError):
            allocator.release(0)
        with pytest.raises(ValueError):
            allocator.retain(1)
        with pytest.raises(ValueError):
            allocator.retain(5)
        with pytest.raises(ValueError):
            BlockAllocator(0)
        with pytest.raises(ValueError):
            allocator.reserve(-1)

    def test_drop_index_frees_an_unpinned_cached_block(self):
        allocator = BlockAllocator(1)
        (block,) = allocator.reserve(1)
        allocator.mark_indexed(block)
        allocator.release(block)
        allocator.drop_index(block)
        assert allocator.counts()["free"] == 1
        allocator.check_invariants()


class TestPrefixKeys:

    def context(self, **overrides):
        values = {"model_key": "m@rev1", "dtype": "float32", "block_size": 4}
        values.update(overrides)
        return PrefixContext(**values)

    def test_only_full_blocks_have_keys(self):
        assert len(block_keys(self.context(), list(range(9)))) == 2
        assert block_keys(self.context(), [1, 2, 3]) == []

    def test_keys_are_a_chain_over_the_whole_prefix(self):
        a = block_keys(self.context(), [1, 2, 3, 4, 5, 6, 7, 8])
        b = block_keys(self.context(), [9, 9, 9, 9, 5, 6, 7, 8])
        assert a[1] != b[1]

    def test_revision_dtype_and_block_size_change_the_key(self):
        tokens = [1, 2, 3, 4]
        base = block_keys(self.context(), tokens)
        assert block_keys(self.context(model_key="m@rev2"), tokens) != base
        assert block_keys(self.context(dtype="float16"), tokens) != base
        assert block_keys(self.context(block_size=2), tokens) != base

    def test_index_rejects_duplicate_keys_and_blocks(self):
        index = PrefixIndex()
        assert index.insert("k", 1)
        assert not index.insert("k", 2)
        assert not index.insert("j", 1)
        assert index.remove_block(1) == "k"
        assert len(index) == 0


class TestBlockTable:

    def test_locate_at_block_boundaries(self):
        table = BlockTable(seq_id="s", block_size=4, length=9)
        assert table.locate(0) == (0, 0)
        assert table.locate(3) == (0, 3)
        assert table.locate(4) == (1, 0)
        assert table.locate(8) == (2, 0)
        with pytest.raises(IndexError):
            table.locate(9)

    def test_blocks_for_rounds_up(self):
        table = BlockTable(seq_id="s", block_size=4)
        assert [table.blocks_for(n) for n in (0, 1, 4, 5)] == [0, 1, 1, 2]
