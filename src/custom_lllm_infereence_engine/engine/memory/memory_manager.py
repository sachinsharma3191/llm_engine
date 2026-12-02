"""Sequence lifecycle over the block pool: prefix reuse, COW, fork, rollback, release.

Write protocol for every step that adds tokens:

1. ``prepare(seq, n)`` reserves every block the write needs, including copies
   of shared or indexed blocks, all at once. If that fails nothing changes.
2. The caller runs the model and computes new keys and values.
3. ``commit(seq, tokens, keys, values)`` scatters them into the reserved
   blocks, advances the length and indexes any newly full blocks.

Only private, unindexed blocks (refcount 1, not in the prefix index) are written
in place. Anything else is copied first, so a cached or shared block never
changes under another sequence.
"""

from collections.abc import Sequence

import torch

from .block_allocator import BlockAllocator, OutOfBlocks
from .block_table import BlockTable
from .kv_cache import BlockPool, KVCacheSpec
from .offloading import HostOffloadStore
from .prefix_cache import PrefixContext, PrefixIndex, block_keys


class KVCacheManager:

    def __init__(
        self,
        spec: KVCacheSpec,
        num_blocks: int,
        *,
        device: torch.device | str,
        model_key: str,
        enable_prefix_cache: bool = True,
        offload: bool = False,
        allow_reduced_precision: bool = False,
    ) -> None:
        if spec.reduced_precision and not allow_reduced_precision:
            raise ValueError(
                "Reduced-precision KV storage requires allow_reduced_precision=True"
            )
        if not model_key:
            raise ValueError("model_key must identify the model and revision")
        self.spec = spec
        self.device = torch.device(device)
        self.pool = BlockPool(spec, num_blocks, self.device)
        self.allocator = BlockAllocator(num_blocks, on_evict=self._on_evict)
        self.index = PrefixIndex()
        self.offload_store = HostOffloadStore() if offload else None
        self.context = PrefixContext(
            model_key=model_key,
            dtype=str(spec.compute_dtype),
            block_size=spec.block_size,
        )
        self.prefix_enabled = enable_prefix_cache
        self._tables: dict[str, BlockTable] = {}
        self._prepared: dict[str, int] = {}
        self.prefix_block_hits = 0
        self.prefix_block_misses = 0
        self.reused_tokens = 0
        self.offloads = 0
        self.restores = 0

    # ------------------------------------------------------------------
    # Sequence lifecycle
    # ------------------------------------------------------------------

    def has_sequence(self, seq_id: str) -> bool:
        return seq_id in self._tables

    def length(self, seq_id: str) -> int:
        return self.table(seq_id).length

    def table(self, seq_id: str) -> BlockTable:
        try:
            return self._tables[seq_id]
        except KeyError as exc:
            raise KeyError(f"Unknown sequence {seq_id!r}") from exc

    def open(self, seq_id: str, tokens: Sequence[int]) -> int:
        """Start a sequence and reuse cached full blocks of its prompt.

        Returns how many leading tokens already have KV present. At least one
        token is always left to compute, so the caller can still get logits.
        """
        if seq_id in self._tables:
            raise ValueError(f"Sequence {seq_id!r} already exists")
        tokens = [int(token) for token in tokens]
        if not tokens:
            raise ValueError("A sequence needs at least one token")
        size = self.spec.block_size
        reusable = (len(tokens) - 1) // size if self.prefix_enabled else 0
        reused = self._match_prefix(tokens, reusable)
        cached = len(reused) * size
        table = BlockTable(
            seq_id=seq_id,
            block_size=size,
            blocks=reused,
            tokens=tokens[:cached],
            length=cached,
            registered_blocks=len(reused),
        )
        self._tables[seq_id] = table
        self.reused_tokens += cached
        return cached

    def _match_prefix(self, tokens: list[int], reusable: int) -> list[int]:
        if reusable == 0:
            return []
        keys = block_keys(self.context, tokens)[:reusable]
        reused: list[int] = []
        try:
            for key in keys:
                block = self.index.lookup(key)
                if block is not None:
                    self.allocator.retain(block)
                elif self.offload_store is not None and key in self.offload_store:
                    block = self._restore(key)
                else:
                    break
                reused.append(block)
            self.prefix_block_hits += len(reused)
            self.prefix_block_misses += reusable - len(reused)
            return reused
        except OutOfBlocks:
            for block in reused:
                self.allocator.release(block)
            raise

    def _restore(self, key: str) -> int:
        (block,) = self.allocator.reserve(1)
        keys, values = self.offload_store.take(key)
        self.pool.write_block(block, keys, values)
        self.index.insert(key, block)
        self.allocator.mark_indexed(block)
        self.restores += 1
        return block

    def fork(self, source: str, target: str) -> None:
        """Share every block with a new sequence. Writes on either side copy first."""
        if target in self._tables:
            raise ValueError(f"Sequence {target!r} already exists")
        src = self.table(source)
        for block in src.blocks:
            self.allocator.retain(block)
        self._tables[target] = BlockTable(
            seq_id=target,
            block_size=src.block_size,
            blocks=list(src.blocks),
            tokens=list(src.tokens),
            length=src.length,
            registered_blocks=src.registered_blocks,
        )

    def truncate(self, seq_id: str, length: int) -> None:
        """Roll a sequence back to ``length`` tokens and release the blocks past it."""
        table = self.table(seq_id)
        if not 0 <= length <= table.length:
            raise ValueError(f"Cannot truncate length {table.length} to {length}")
        keep = table.blocks_for(length)
        for block in table.blocks[keep:]:
            self.allocator.release(block)
        del table.blocks[keep:]
        del table.tokens[length:]
        table.length = length
        table.registered_blocks = min(
            table.registered_blocks, length // table.block_size
        )
        self._prepared.pop(seq_id, None)

    def release(self, seq_id: str) -> None:
        """Drop a sequence. Its full indexed blocks stay cached for reuse."""
        table = self.table(seq_id)
        for block in table.blocks:
            self.allocator.release(block)
        del self._tables[seq_id]
        self._prepared.pop(seq_id, None)

    # ------------------------------------------------------------------
    # Write protocol
    # ------------------------------------------------------------------

    def prepare(self, seq_id: str, count: int) -> None:
        """Reserve every block needed to append ``count`` tokens. Atomic."""
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        table = self.table(seq_id)
        size = table.block_size
        start = table.length
        first = start // size
        last = (start + count - 1) // size
        new_blocks = max(0, last + 1 - len(table.blocks))
        cow = [
            index
            for index in range(first, min(last + 1, len(table.blocks)))
            if not self._is_private(table.blocks[index])
        ]
        reserved = self.allocator.reserve(new_blocks + len(cow))
        for index in cow:
            fresh = reserved.pop()
            old = table.blocks[index]
            self.pool.copy_block(old, fresh)
            self.allocator.release(old)
            table.blocks[index] = fresh
        table.blocks.extend(reserved)
        self._prepared[seq_id] = count

    def commit(
        self,
        seq_id: str,
        tokens: Sequence[int],
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Write ``[layers, kv_heads, n, head_dim]`` keys and values for ``tokens``."""
        table = self.table(seq_id)
        count = len(tokens)
        if self._prepared.get(seq_id) != count:
            raise RuntimeError("commit must follow prepare with the same token count")
        if keys.shape[2] != count or values.shape[2] != count:
            raise ValueError("keys and values must cover exactly the committed tokens")
        size = table.block_size
        positions = torch.arange(table.length, table.length + count)
        block_ids = torch.tensor(
            [table.blocks[int(p) // size] for p in positions], device=self.device
        )
        offsets = (positions % size).to(self.device)
        self.pool.write_positions(
            block_ids,
            offsets,
            keys.to(self.device),
            values.to(self.device),
        )
        table.length += count
        table.tokens.extend(int(token) for token in tokens)
        del self._prepared[seq_id]
        self._register_full_blocks(table)

    def gather(self, seq_id: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Dense keys and values ``[layers, kv_heads, length, head_dim]``, or None if empty."""
        table = self.table(seq_id)
        if table.length == 0:
            return None
        count = table.blocks_for(table.length)
        ids = torch.tensor(table.blocks[:count], device=self.device)
        keys, values = self.pool.read_blocks(ids)
        keys = keys[:, :, : table.length].to(self.spec.compute_dtype)
        values = values[:, :, : table.length].to(self.spec.compute_dtype)
        return keys, values

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _is_private(self, block: int) -> bool:
        return self.allocator.refcount(block) == 1 and not self.allocator.is_indexed(
            block
        )

    def _register_full_blocks(self, table: BlockTable) -> None:
        if not self.prefix_enabled:
            return
        keys = block_keys(self.context, table.tokens)
        full = min(table.length // table.block_size, len(keys))
        for index in range(table.registered_blocks, full):
            block = table.blocks[index]
            if self.allocator.is_indexed(block):
                continue
            if self.index.insert(keys[index], block):
                self.allocator.mark_indexed(block)
        table.registered_blocks = max(table.registered_blocks, full)

    def _on_evict(self, block: int) -> None:
        key = self.index.remove_block(block)
        if key is not None and self.offload_store is not None:
            keys, values = self.pool.read_block(block)
            self.offload_store.store(key, keys, values)
            self.offloads += 1

    def stats(self) -> dict:
        counts = self.allocator.counts()
        used_tokens = sum(table.length for table in self._tables.values())
        table_slots = sum(
            len(table.blocks) * table.block_size for table in self._tables.values()
        )
        allocated_blocks = counts["active"] + counts["cached"]
        return {
            **counts,
            "block_size": self.spec.block_size,
            "logical_bytes": used_tokens * self.spec.bytes_per_token,
            "allocated_bytes": allocated_blocks * self.spec.bytes_per_block,
            "fragmentation": 0.0 if table_slots == 0 else 1 - used_tokens / table_slots,
            "prefix_block_hits": self.prefix_block_hits,
            "prefix_block_misses": self.prefix_block_misses,
            "reused_tokens": self.reused_tokens,
            "evictions": self.allocator.evictions,
            "offloads": self.offloads,
            "restores": self.restores,
            "sequences": len(self._tables),
        }

    def check_invariants(self) -> None:
        """Raise AssertionError if accounting disagrees with the live sequences."""
        self.allocator.check_invariants()
        references: dict[int, int] = {}
        for table in self._tables.values():
            if table.length > len(table.blocks) * table.block_size:
                raise AssertionError(f"{table.seq_id} length exceeds its blocks")
            for block in table.blocks:
                references[block] = references.get(block, 0) + 1
        for block in range(self.allocator.num_blocks):
            if self.allocator.refcount(block) != references.get(block, 0):
                raise AssertionError(
                    f"Block {block} refcount disagrees with its owners"
                )
