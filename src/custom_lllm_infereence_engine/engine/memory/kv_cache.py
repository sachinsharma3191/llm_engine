"""KV cache contract and tensor storage.

Layout per block: ``[layers, kv_heads, block_size, head_dim]`` for keys and
values, stored in ``storage_dtype``. Compute always runs in ``compute_dtype``.
When the two differ (reduced-precision KV storage), the manager requires an
explicit opt-in.
"""

from dataclasses import dataclass

import torch


def _dtype_bytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


@dataclass(frozen=True)
class KVCacheSpec:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    compute_dtype: torch.dtype
    storage_dtype: torch.dtype

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_dim", "block_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.compute_dtype, torch.dtype) or not isinstance(
            self.storage_dtype, torch.dtype
        ):
            raise TypeError("compute_dtype and storage_dtype must be torch dtypes")

    @property
    def reduced_precision(self) -> bool:
        return self.storage_dtype != self.compute_dtype

    @property
    def bytes_per_token(self) -> int:
        """Logical bytes for one token across all layers, keys plus values."""
        return (
            2
            * self.num_layers
            * self.num_kv_heads
            * self.head_dim
            * _dtype_bytes(self.storage_dtype)
        )

    @property
    def bytes_per_block(self) -> int:
        return self.bytes_per_token * self.block_size

    @classmethod
    def from_model_config(
        cls,
        config,
        *,
        compute_dtype: torch.dtype,
        block_size: int = 16,
        storage_dtype: torch.dtype | None = None,
    ) -> "KVCacheSpec":
        heads = config.num_attention_heads
        kv_heads = getattr(config, "num_key_value_heads", None) or heads
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
        return cls(
            num_layers=config.num_hidden_layers,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            compute_dtype=compute_dtype,
            storage_dtype=storage_dtype or compute_dtype,
        )


class BlockPool:
    """Preallocated key and value tensors for every physical block."""

    def __init__(
        self, spec: KVCacheSpec, num_blocks: int, device: torch.device
    ) -> None:
        self.spec = spec
        self.num_blocks = num_blocks
        shape = (
            spec.num_layers,
            num_blocks,
            spec.num_kv_heads,
            spec.block_size,
            spec.head_dim,
        )
        self.keys = torch.zeros(shape, dtype=spec.storage_dtype, device=device)
        self.values = torch.zeros(shape, dtype=spec.storage_dtype, device=device)

    def read_block(self, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Copies of one block, shaped ``[layers, kv_heads, block_size, head_dim]``."""
        return self.keys[:, block].clone(), self.values[:, block].clone()

    def write_block(self, block: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys[:, block].copy_(keys.to(self.keys.device, self.spec.storage_dtype))
        self.values[:, block].copy_(
            values.to(self.values.device, self.spec.storage_dtype)
        )

    def copy_block(self, source: int, target: int) -> None:
        self.keys[:, target].copy_(self.keys[:, source])
        self.values[:, target].copy_(self.values[:, source])

    def read_blocks(self, block_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather blocks as ``[layers, kv_heads, len(ids) * block_size, head_dim]``."""
        keys = self.keys.index_select(1, block_ids)
        values = self.values.index_select(1, block_ids)
        return self._flatten(keys), self._flatten(values)

    def write_positions(
        self,
        block_ids: torch.Tensor,
        offsets: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Scatter ``[layers, kv_heads, n, head_dim]`` into (block, offset) slots."""
        self.keys[:, block_ids, :, offsets, :] = keys.permute(2, 0, 1, 3).to(
            self.keys.dtype
        )
        self.values[:, block_ids, :, offsets, :] = values.permute(2, 0, 1, 3).to(
            self.values.dtype
        )

    @staticmethod
    def _flatten(tensor: torch.Tensor) -> torch.Tensor:
        # [layers, nblocks, heads, block, dim] -> [layers, heads, nblocks*block, dim]
        layers, count, heads, block, dim = tensor.shape
        return tensor.permute(0, 2, 1, 3, 4).reshape(layers, heads, count * block, dim)
