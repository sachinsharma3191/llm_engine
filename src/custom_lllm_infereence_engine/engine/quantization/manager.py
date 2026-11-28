"""Applies a quantization policy across a model's modules.

This is the façade the loader talks to: it pairs a precision with an optional
granularity config, resolves the quantizer once, and reports measured results
per weight.

On what it does and does not claim: ``quantize_module`` with
``write_back=True`` performs *simulation* — each weight is quantized,
immediately reconstructed and written back at full width. That measures the
accuracy a precision would cost without changing how the model executes, and it
does **not** reduce resident memory. With ``write_back=False`` the
``QuantizedTensor`` payloads are returned for the caller to keep, which is a
real memory saving, but nothing in this engine can yet run a forward pass from
packed weights. Neither mode makes inference faster, and
``stores_compressed_weights`` on the report says which happened.
"""

from dataclasses import dataclass, field

import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.analysis.analyzer import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

# Weights worth quantizing: matrices. Biases and norm scales are 1-D and tiny,
# and quantizing them costs accuracy for no meaningful saving.
DEFAULT_MINIMUM_DIMENSIONS = 2


@dataclass(frozen=True)
class WeightReport:
    """Measured outcome for a single tensor."""

    name: str
    precision: str
    granularity: str
    group_size: int | None

    num_parameters: int
    num_groups: int
    padding_elements: int

    data_memory_bytes: int
    metadata_memory_bytes: int
    total_memory_bytes: int
    original_memory_bytes: int

    compression_ratio: float
    memory_reduction_percentage: float

    mean_absolute_error: float
    max_absolute_error: float
    relative_l2_error: float

    # Q10 additions. Defaulted so a caller constructing this by name against
    # the earlier field set still works.
    mean_squared_error: float = 0.0
    root_mean_squared_error: float = 0.0
    relative_l2_error_percentage: float = 0.0
    cosine_similarity: float | None = None
    effective_bits_per_weight: float = 0.0
    metadata_overhead_percentage: float = 0.0


@dataclass(frozen=True)
class ModuleReport:
    """Measured outcome across every weight the policy touched."""

    precision: str
    granularity: str
    group_size: int | None

    weights: tuple[WeightReport, ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()

    # False when the weights were reconstructed in place, which is the
    # simulation path and saves no memory at run time.
    stores_compressed_weights: bool = False

    payloads: dict[str, QuantizedTensor] = field(default_factory=dict)

    @property
    def num_parameters(self) -> int:
        return sum(report.num_parameters for report in self.weights)

    @property
    def original_memory_bytes(self) -> int:
        return sum(report.original_memory_bytes for report in self.weights)

    @property
    def total_memory_bytes(self) -> int:
        return sum(report.total_memory_bytes for report in self.weights)

    @property
    def compression_ratio(self) -> float:

        if self.total_memory_bytes == 0:
            return 0.0

        return self.original_memory_bytes / self.total_memory_bytes

    @property
    def effective_bits_per_weight(self) -> float:

        if self.num_parameters == 0:
            return 0.0

        return self.total_memory_bytes * 8 / self.num_parameters


class QuantizationManager:
    """A precision plus an optional granularity, applied to tensors."""

    def __init__(
        self,
        precision: PrecisionType,
        config: QuantizationConfig | None = None,
    ):

        self.precision = PrecisionType(precision)

        self.config = config

        # Resolved once: the registry rejects a granularity the format cannot
        # honour, so an invalid policy fails here rather than per weight.
        self._quantizer = QuantizerRegistry.get(self.precision, config)

    # ------------------------------------------------------------------
    # Description
    # ------------------------------------------------------------------

    @property
    def quantizer(self):
        return self._quantizer

    @property
    def granularity(self) -> QuantizationGranularity:

        if self.config is None:
            return QuantizationGranularity.PER_TENSOR

        return self.config.granularity

    @property
    def group_size(self) -> int | None:

        if self.config is None:
            return None

        if self.config.granularity is not QuantizationGranularity.PER_GROUP:
            return None

        return self.config.group_size

    @property
    def implementation(self) -> str:
        return self._quantizer.implementation

    def unsupported_reason(self, device: torch.device) -> str | None:

        return QuantizationCapabilities.get_unsupported_reason(
            self.precision,
            device,
        )

    def is_supported(self, device: torch.device) -> bool:

        return self.unsupported_reason(device) is None

    # ------------------------------------------------------------------
    # Single tensors
    # ------------------------------------------------------------------

    def quantize(self, weights: torch.Tensor) -> QuantizedTensor:

        return self._quantizer.quantize(weights)

    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:

        return self._quantizer.dequantize(quantized)

    def measure(
        self,
        name: str,
        weights: torch.Tensor,
    ) -> tuple[WeightReport, QuantizedTensor, torch.Tensor]:
        """Quantize, reconstruct, and report what it cost."""

        quantized = self.quantize(weights)

        reconstructed = self.dequantize(quantized)

        # One analysis, reusing the reconstruction rather than decoding twice.
        analysis = QuantizationAnalyzer.analyze(
            weights,
            quantized,
            reconstructed=reconstructed,
        )

        error = analysis.error
        memory = analysis.memory

        report = WeightReport(
            name=name,
            precision=self.precision.value,
            granularity=self.granularity.value,
            group_size=self.group_size,
            num_parameters=quantized.num_parameters,
            num_groups=quantized.num_groups,
            padding_elements=quantized.padding_elements,
            data_memory_bytes=quantized.data_memory_bytes,
            metadata_memory_bytes=quantized.metadata_memory_bytes,
            total_memory_bytes=quantized.total_memory_bytes,
            original_memory_bytes=quantized.original_memory_bytes,
            compression_ratio=quantized.compression_ratio,
            memory_reduction_percentage=quantized.memory_reduction_percentage,
            mean_absolute_error=error.mean_absolute_error,
            max_absolute_error=error.max_absolute_error,
            relative_l2_error=error.relative_l2_error,
            mean_squared_error=error.mean_squared_error,
            root_mean_squared_error=error.root_mean_squared_error,
            relative_l2_error_percentage=error.relative_l2_error_percentage,
            cosine_similarity=error.cosine_similarity,
            effective_bits_per_weight=memory.effective_bits_per_weight,
            metadata_overhead_percentage=memory.metadata_overhead_percentage,
        )

        return report, quantized, reconstructed

    # ------------------------------------------------------------------
    # Whole modules
    # ------------------------------------------------------------------

    @torch.no_grad()
    def quantize_module(
        self,
        module: torch.nn.Module,
        write_back: bool = False,
        minimum_dimensions: int = DEFAULT_MINIMUM_DIMENSIONS,
    ) -> ModuleReport:
        """Apply the policy to every parameter worth quantizing.

        ``write_back=True`` replaces each parameter with its reconstruction,
        which simulates the precision's accuracy cost without reducing memory.
        ``write_back=False`` keeps the payloads on the report instead.
        """

        weights: list[WeightReport] = []
        skipped: list[tuple[str, str]] = []
        payloads: dict[str, QuantizedTensor] = {}

        for name, parameter in module.named_parameters():

            if parameter.ndim < minimum_dimensions:
                skipped.append(
                    (name, f"{parameter.ndim}-D, below the matrix threshold")
                )
                continue

            reason = self.unsupported_reason(parameter.device)

            if reason is not None:
                skipped.append((name, reason))
                continue

            report, quantized, reconstructed = self.measure(name, parameter.data)

            weights.append(report)

            if write_back:
                parameter.data.copy_(reconstructed)
            else:
                payloads[name] = quantized

        return ModuleReport(
            precision=self.precision.value,
            granularity=self.granularity.value,
            group_size=self.group_size,
            weights=tuple(weights),
            skipped=tuple(skipped),
            stores_compressed_weights=not write_back and bool(payloads),
            payloads=payloads,
        )
