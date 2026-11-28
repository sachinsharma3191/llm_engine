"""The single entry point for quantization error and memory analysis.

Every caller that used to compute its own error terms goes through this: the
benchmarks, the manager's per-weight report, and the base quantizer's
``calculate_error``.

Dequantization is delegated rather than reimplemented. Pass a reconstruction
if one is already in hand and it is used as given, so nothing is decoded
twice.
"""

from typing import Protocol

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis.error_metrics import (
    ErrorMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.analysis.memory_metrics import (
    MemoryMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.analysis.report import (
    QuantizationAnalysisReport,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)


class SupportsDequantize(Protocol):
    """Anything that can turn a payload back into weights.

    Both QuantizationManager and every quantizer satisfy this, so the analyzer
    does not need to know which it was handed and no import cycle is created.
    """

    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor: ...


class QuantizationAnalyzer:
    """Error and memory analysis over a quantized tensor."""

    # ------------------------------------------------------------------
    # Error only
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_error(
        original: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> ErrorMetrics:
        """Compare two tensors with no quantization involved."""

        return ErrorMetrics.compute(original, reconstructed)

    @staticmethod
    def error_only_report(
        original: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> QuantizationAnalysisReport:
        """An error analysis with no memory section."""

        return QuantizationAnalysisReport(
            error=ErrorMetrics.compute(original, reconstructed),
            memory=None,
            original_shape=tuple(original.shape),
            original_dtype=original.dtype,
            quantization_precision=None,
            quantization_granularity=None,
            group_size=None,
            device=original.device,
        )

    # ------------------------------------------------------------------
    # Memory only
    # ------------------------------------------------------------------

    @staticmethod
    def analyze_memory(quantized: QuantizedTensor) -> MemoryMetrics:
        """Measure storage without reconstructing anything."""

        return MemoryMetrics.from_quantized(quantized)

    # ------------------------------------------------------------------
    # Both
    # ------------------------------------------------------------------

    @staticmethod
    def analyze(
        original: torch.Tensor,
        quantized: QuantizedTensor,
        reconstructed: torch.Tensor | None = None,
        dequantizer: SupportsDequantize | None = None,
    ) -> QuantizationAnalysisReport:
        """Full analysis of one quantized tensor.

        ``reconstructed`` is used as given when supplied, which is how a
        caller that already decoded the payload avoids decoding it again.
        Otherwise ``dequantizer`` is asked for it; one of the two is required.
        """

        if not isinstance(quantized, QuantizedTensor):
            raise TypeError("quantized must be a QuantizedTensor")

        if reconstructed is None:

            if dequantizer is None:
                raise ValueError(
                    "Provide either a reconstructed tensor or a dequantizer"
                )

            reconstructed = dequantizer.dequantize(quantized)

        error = ErrorMetrics.compute(original, reconstructed)

        memory = MemoryMetrics.from_quantized(quantized)

        layout = quantized.layout

        return QuantizationAnalysisReport(
            error=error,
            memory=memory,
            original_shape=tuple(original.shape),
            original_dtype=original.dtype,
            quantization_precision=quantized.precision.value,
            quantization_granularity=(
                layout.granularity.value if layout is not None else "per_tensor"
            ),
            group_size=(
                layout.elements_per_group if layout is not None else None
            ),
            device=original.device,
        )

    # ------------------------------------------------------------------
    # Round trip
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def analyze_round_trip(
        original: torch.Tensor,
        quantizer: SupportsDequantize,
    ) -> QuantizationAnalysisReport:
        """Quantize, reconstruct and analyse in one call.

        ``quantizer`` is anything with quantize/dequantize: a quantizer from
        the registry or a QuantizationManager.
        """

        quantized = quantizer.quantize(original)

        reconstructed = quantizer.dequantize(quantized)

        return QuantizationAnalyzer.analyze(
            original,
            quantized,
            reconstructed=reconstructed,
        )
