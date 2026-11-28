from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import GranularityLayout


@dataclass(frozen=True)
class QuantizedTensor:
    data: torch.Tensor
    scale: torch.Tensor | None
    precision: PrecisionType

    original_shape: torch.Size
    original_dtype: torch.dtype

    zero_point: torch.Tensor | None = None
    layout: GranularityLayout | None = None

    # Lookup table for the codebook formats (NF4, FP4); shared per device,
    # but counted here because a single tensor cannot be decoded without it.
    codebook: torch.Tensor | None = None

    @property
    def num_parameters(self) -> int:
        return self.original_shape.numel()

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def data_memory_bytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    @property
    def metadata_memory_bytes(self) -> int:

        memory = 0

        if self.scale is not None:
            memory += self.scale.numel() * self.scale.element_size()

        if self.zero_point is not None:
            memory += self.zero_point.numel() * self.zero_point.element_size()

        if self.codebook is not None:
            memory += self.codebook.numel() * self.codebook.element_size()

        return memory

    @property
    def total_memory_bytes(self) -> int:
        return self.data_memory_bytes + self.metadata_memory_bytes

    @property
    def original_memory_bytes(self) -> int:

        element_size = torch.empty(
            (),
            dtype=self.original_dtype,
        ).element_size()

        return self.num_parameters * element_size

    @property
    def compression_ratio(self) -> float:

        if self.total_memory_bytes == 0:
            return 0.0

        return self.original_memory_bytes / self.total_memory_bytes

    @property
    def memory_reduction_percentage(self) -> float:

        if self.original_memory_bytes == 0:
            return 0.0

        return (1 - self.total_memory_bytes / self.original_memory_bytes) * 100

    @property
    def padded_num_parameters(self) -> int:

        if self.layout is None:
            return self.num_parameters

        return self.layout.padded_numel

    @property
    def num_groups(self) -> int:

        if self.layout is None:
            return 1

        return self.layout.num_groups

    @property
    def padding_elements(self) -> int:

        return (
                self.padded_num_parameters
                - self.num_parameters
        )