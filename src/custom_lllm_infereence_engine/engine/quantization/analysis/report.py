"""The structured result of analysing one quantized tensor."""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis.error_metrics import (
    ErrorMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.analysis.memory_metrics import (
    MemoryMetrics,
)


@dataclass(frozen=True)
class QuantizationAnalysisReport:
    """Error and memory for one tensor, with the policy that produced it."""

    error: ErrorMetrics

    # None for an error-only analysis, where no quantized payload exists.
    memory: MemoryMetrics | None

    original_shape: tuple[int, ...]
    original_dtype: torch.dtype

    # None for an error-only analysis.
    quantization_precision: str | None
    quantization_granularity: str | None
    group_size: int | None

    device: torch.device

    @property
    def is_error_only(self) -> bool:
        return self.memory is None

    @property
    def number_of_weights(self) -> int:
        from math import prod

        return prod(self.original_shape) if self.original_shape else 1

    def summary(self) -> str:
        """One line, for a benchmark row or a log."""

        error = self.error

        head = (
            f"{self.quantization_precision or 'error-only'}"
            f" {self.quantization_granularity or ''}".strip()
        )

        cosine = (
            "undefined"
            if error.cosine_similarity is None
            else f"{error.cosine_similarity:.6f}"
        )

        body = (
            f"relL2 {error.relative_l2_error_percentage:.5f}% "
            f"MAE {error.mean_absolute_error:.8f} "
            f"cos {cosine}"
        )

        if self.memory is None:
            return f"{head}: {body}"

        memory = self.memory

        return (
            f"{head}: {body} | "
            f"{memory.effective_bits_per_weight:.3f} bits/weight "
            f"{memory.compression_ratio:.2f}x "
            f"meta {memory.metadata_overhead_percentage:.2f}%"
        )
