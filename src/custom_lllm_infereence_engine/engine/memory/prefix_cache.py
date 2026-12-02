"""Content keys for reusable full KV blocks.

A block's key is a hash chain: it covers the model revision, the dtype, the
block size, every earlier block's key, and this block's tokens. So a key
matches only when the whole prefix up to that block matches, at the same
absolute positions, for the same model and dtype.
"""

import hashlib
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixContext:
    """Identity of the model and numerics a cached block was computed under."""

    model_key: str
    dtype: str
    block_size: int

    def digest(self) -> bytes:
        payload = f"{self.model_key}|{self.dtype}|{self.block_size}".encode()
        return hashlib.sha256(payload).digest()


def block_keys(
    context: PrefixContext, tokens: list[int] | tuple[int, ...]
) -> list[str]:
    """Keys for each full block of ``tokens``. A trailing partial block has no key."""
    keys: list[str] = []
    parent = context.digest()
    size = context.block_size
    for start in range(0, len(tokens) - size + 1, size):
        block = tokens[start : start + size]
        packed = struct.pack(f"<{len(block)}q", *block)
        parent = hashlib.sha256(parent + packed).digest()
        keys.append(parent.hex())
    return keys


class PrefixIndex:
    """Maps content keys to the physical block that holds that content."""

    def __init__(self) -> None:
        self._block_for_key: dict[str, int] = {}
        self._key_for_block: dict[int, str] = {}

    def __len__(self) -> int:
        return len(self._block_for_key)

    def lookup(self, key: str) -> int | None:
        return self._block_for_key.get(key)

    def contains_key(self, key: str) -> bool:
        return key in self._block_for_key

    def key_for_block(self, block: int) -> str | None:
        return self._key_for_block.get(block)

    def insert(self, key: str, block: int) -> bool:
        """Index ``block`` under ``key``. Returns False if the key is taken."""
        if key in self._block_for_key or block in self._key_for_block:
            return False
        self._block_for_key[key] = block
        self._key_for_block[block] = key
        return True

    def remove_block(self, block: int) -> str | None:
        key = self._key_for_block.pop(block, None)
        if key is not None:
            del self._block_for_key[key]
        return key
