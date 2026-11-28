"""What a quantized representation actually occupies.

Every figure is derived from the tensors a ``QuantizedTensor`` holds, so a
4-bit format reports 4 bits only because its payload is genuinely packed two
codes per byte, and group padding is counted because it is really stored.

Scope: this measures **tensor payload and metadata storage**. It is not peak
process memory, not GPU allocator reservation, and not the temporary buffers
dequantization allocates while running.

Logical against allocated bytes
-------------------------------
The headline figures are logical: ``numel() * element_size()``. A tensor that
is a view over a larger buffer occupies more than that, so
``*_storage_bytes`` reports what the underlying storage actually reserves and
``shares_storage`` says when the two differ. Comparisons between formats use
the logical numbers, because that is what a saved or transmitted payload
costs.
"""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)

BITS_PER_BYTE = 8


def logical_bytes(tensor: torch.Tensor | None) -> int:
    """What the elements themselves occupy."""

    if tensor is None:
        return 0

    return tensor.numel() * tensor.element_size()


def storage_bytes(tensor: torch.Tensor | None) -> int:
    """What the underlying buffer reserves, which a view inflates."""

    if tensor is None:
        return 0

    return tensor.untyped_storage().nbytes()


@dataclass(frozen=True)
class MemoryMetrics:
    """Measured storage for one quantized tensor."""

    original_precision: str
    quantized_precision: str

    number_of_weights: int

    original_memory_bytes: int

    quantized_data_memory_bytes: int

    scale_memory_bytes: int
    zero_point_memory_bytes: int
    additional_metadata_memory_bytes: int
    total_metadata_memory_bytes: int

    total_quantized_memory_bytes: int

    compression_ratio: float
    memory_reduction_percentage: float
    effective_bits_per_weight: float
    metadata_overhead_percentage: float

    # Padding really stored because a channel width did not divide evenly.
    padding_elements: int
    number_of_groups: int

    # Allocated rather than logical, for the view case described above.
    quantized_data_storage_bytes: int
    shares_storage: bool

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    def from_quantized(quantized: QuantizedTensor) -> "MemoryMetrics":
        """Measure a QuantizedTensor produced by any of the quantizers."""

        if not isinstance(quantized, QuantizedTensor):
            raise TypeError("quantized must be a QuantizedTensor")

        original_dtype = quantized.original_dtype

        if not original_dtype.is_floating_point:
            # The source would itself have been an encoded payload, so its
            # logical byte count here would describe codes rather than
            # weights and every ratio below would be wrong.
            raise ValueError(
                f"Cannot analyse requantization of a {original_dtype} source; "
                "memory analysis expects floating-point original weights"
            )

        weights = quantized.num_parameters

        original_memory = quantized.original_memory_bytes

        data_memory = logical_bytes(quantized.data)

        scale_memory = logical_bytes(quantized.scale)
        zero_point_memory = logical_bytes(quantized.zero_point)
        additional_memory = logical_bytes(quantized.codebook)

        total_metadata = scale_memory + zero_point_memory + additional_memory

        total_quantized = data_memory + total_metadata

        data_storage = storage_bytes(quantized.data)

        return MemoryMetrics(
            original_precision=str(original_dtype).removeprefix("torch."),
            quantized_precision=quantized.precision.value,
            number_of_weights=weights,
            original_memory_bytes=original_memory,
            quantized_data_memory_bytes=data_memory,
            scale_memory_bytes=scale_memory,
            zero_point_memory_bytes=zero_point_memory,
            additional_metadata_memory_bytes=additional_memory,
            total_metadata_memory_bytes=total_metadata,
            total_quantized_memory_bytes=total_quantized,
            compression_ratio=MemoryMetrics._ratio(
                original_memory, total_quantized
            ),
            memory_reduction_percentage=MemoryMetrics._reduction(
                original_memory, total_quantized
            ),
            effective_bits_per_weight=MemoryMetrics._bits_per_weight(
                total_quantized, weights
            ),
            metadata_overhead_percentage=MemoryMetrics._ratio_percentage(
                total_metadata, total_quantized
            ),
            padding_elements=quantized.padding_elements,
            number_of_groups=quantized.num_groups,
            quantized_data_storage_bytes=data_storage,
            shares_storage=data_storage != data_memory,
        )

    # ------------------------------------------------------------------
    # Formulas
    # ------------------------------------------------------------------

    @staticmethod
    def _ratio(original: int, quantized: int) -> float:
        """OriginalMemory / TotalQuantizedMemory."""

        if quantized == 0:
            return 0.0

        return original / quantized

    @staticmethod
    def _reduction(original: int, quantized: int) -> float:
        """(1 - TotalQuantizedMemory / OriginalMemory) * 100.

        Negative when the encoding is larger than the source, which happens
        for FP64 from an FP32 tensor and for fine groups on narrow formats.
        """

        if original == 0:
            return 0.0

        return (1 - quantized / original) * 100.0

    @staticmethod
    def _bits_per_weight(quantized: int, weights: int) -> float:
        """TotalQuantizedMemory * 8 / OriginalNumberOfWeights."""

        if weights == 0:
            return 0.0

        return quantized * BITS_PER_BYTE / weights

    @staticmethod
    def _ratio_percentage(part: int, whole: int) -> float:
        """TotalMetadataMemory / TotalQuantizedMemory * 100."""

        if whole == 0:
            return 0.0

        return part / whole * 100.0

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    @property
    def saves_memory(self) -> bool:
        return self.total_quantized_memory_bytes < self.original_memory_bytes

    @property
    def metadata_cancels_the_saving(self) -> bool:
        """True when metadata alone pushes the encoding past the source."""

        return (
            self.total_metadata_memory_bytes > 0
            and not self.saves_memory
            and self.quantized_data_memory_bytes < self.original_memory_bytes
        )
