"""Host-memory store for evicted KV blocks that a later request may reuse.

Offload is opt-in. Each stored block is a CPU copy keyed by its prefix content
key. A restore copies it back into a freshly reserved device block.
"""

import torch


class HostOffloadStore:

    def __init__(self) -> None:
        self._blocks: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stored = 0
        self.restored = 0

    def __len__(self) -> int:
        return len(self._blocks)

    def __contains__(self, key: str) -> bool:
        return key in self._blocks

    def host_bytes(self) -> int:
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in self._blocks.values()
        )

    def store(self, key: str, keys: torch.Tensor, values: torch.Tensor) -> None:
        self._blocks[key] = (keys.detach().to("cpu"), values.detach().to("cpu"))
        self.stored += 1

    def take(self, key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        blocks = self._blocks.pop(key, None)
        if blocks is not None:
            self.restored += 1
        return blocks
