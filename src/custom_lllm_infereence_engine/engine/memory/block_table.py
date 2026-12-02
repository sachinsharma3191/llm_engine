"""Per-sequence map from logical token positions to physical blocks."""

from dataclasses import dataclass, field


@dataclass
class BlockTable:
    seq_id: str
    block_size: int
    blocks: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    length: int = 0
    registered_blocks: int = 0

    def blocks_for(self, length: int) -> int:
        return -(-length // self.block_size)

    def locate(self, position: int) -> tuple[int, int]:
        """Block list index and in-block offset for a token position."""
        if not 0 <= position < self.length:
            raise IndexError(
                f"Position {position} outside sequence length {self.length}"
            )
        return position // self.block_size, position % self.block_size
