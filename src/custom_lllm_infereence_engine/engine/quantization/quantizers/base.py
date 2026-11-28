"""The quantizer interface and its shared template implementation.

``BaseQuantizer`` is the contract: a precision plus ``quantize`` and
``dequantize``. Every quantizer in the package is one.

``TemplateQuantizer`` implements that contract once, in terms of a single
``_quantize`` hook, so the input validation, shape and dtype bookkeeping and
``QuantizedTensor`` assembly are written here rather than in all sixteen
formats. Subclasses normally extend it and provide only their own encoding;
overriding ``dequantize`` is for formats whose inverse is not
``(data - zero_point) * scale``.

A format whose encoding does not fit that shape at all can subclass
``BaseQuantizer`` directly and implement both methods itself.
"""

from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)

from custom_lllm_infereence_engine.engine.quantization.analysis.error_metrics import (
    ErrorMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
    NATIVE,
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)


class BaseQuantizer(ABC):
    """What every quantizer offers its caller."""

    precision: PrecisionType

    # "native" when the payload is stored in a real torch dtype,
    # "emulated" when the class packs the values itself in software.
    implementation: ClassVar[str] = NATIVE

    # torch dtype names the storage path needs on the target device, for
    # quantizers whose storage is not the precision's own dtype.
    storage_dtype_names: ClassVar[tuple[str, ...]] = ()

    def __init__(self, precision: PrecisionType):

        self.precision = precision

    # ----------------------------------
    # Public Quantization Interface
    # ----------------------------------

    @abstractmethod
    def quantize(self, weights: torch.Tensor) -> QuantizedTensor:
        """Encode weights, returning the payload and its metadata."""

    @abstractmethod
    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:
        """Decode back to the original shape, dtype and device."""

    # ----------------------------------
    # Capability
    # ----------------------------------

    def required_dtypes(self) -> tuple[str, ...]:
        """torch dtype names this quantizer needs on the target device.

        Defaults to the precision's own dtype, which covers every format
        stored in a native torch dtype, including each FP8 variant.
        """

        if self.storage_dtype_names:
            return self.storage_dtype_names

        if self.precision.dtype_name is None:
            return ()

        return (self.precision.dtype_name,)

    def is_supported(self, device: torch.device) -> bool:

        return self.unsupported_reason(device) is None

    @property
    def has_software_conversion(self) -> bool:
        """Whether this format converts without its own torch dtype.

        True for the formats this package encodes itself. A format whose
        class-level ``implementation`` is "native" can still override this:
        FP8 uses the backend's kernel where there is one and its own codec
        where there is not, so it is native *and* software-capable.
        """

        return self.implementation == EMULATED

    def implementation_for(self, device: torch.device) -> str:
        """Which backend this device would actually use, "native" or
        "emulated".

        The class-level ``implementation`` answers for the format; this
        answers for one device, which is not the same thing once a format
        has both paths.
        """

        return self.implementation

    def native_acceleration(self, device: torch.device) -> None:
        """Always None. See SupportReport for why it cannot be answered."""

        return None

    def unsupported_reason(self, device: torch.device) -> str | None:

        for dtype_name in self.required_dtypes():

            reason = QuantizationCapabilities.probe_dtype(dtype_name, device)

            if reason is not None:
                return reason

        return None

    # ----------------------------------
    # Codebook
    # ----------------------------------

    def codebook(self, device: torch.device) -> torch.Tensor | None:
        """The lookup table this format materializes on the device, if any.

        Returned so QuantizedTensor can account for it; None for the formats
        that encode arithmetically rather than through a table.
        """

        return None

    # ----------------------------------
    # Error Calculation
    # ----------------------------------

    def calculate_error(
        self,
        original: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> dict:
        """The legacy three-key error summary.

        Delegates to ErrorMetrics so there is one implementation of the
        formulas; the key names are kept for callers that predate it.
        """

        metrics = ErrorMetrics.compute(original, reconstructed)

        return {
            "mean_error": metrics.mean_absolute_error,
            "max_error": metrics.max_absolute_error,
            "mse": metrics.mean_squared_error,
        }

    # ----------------------------------
    # Evaluation
    # ----------------------------------

    def evaluate(
        self,
        original: torch.Tensor,
        quantized: QuantizedTensor,
    ) -> dict:

        reconstructed = self.dequantize(quantized)

        errors = self.calculate_error(
            original,
            reconstructed,
        )

        return {
            "precision": self.precision.value,
            "implementation": self.implementation,
            "dtype": str(quantized.data.dtype),
            "original_memory": quantized.original_memory_bytes,
            "data_memory": quantized.data_memory_bytes,
            "metadata_memory": quantized.metadata_memory_bytes,
            "total_memory": quantized.total_memory_bytes,
            "compression_ratio": quantized.compression_ratio,
            "memory_reduction": quantized.memory_reduction_percentage,
            **errors,
            "reconstructed": reconstructed,
        }


class TemplateQuantizer(BaseQuantizer):
    """The interface implemented once, around a single encoding hook.

    Subclasses provide ``_quantize``; everything a caller sees is handled
    here, so no format repeats the validation or the bookkeeping.
    """

    # ----------------------------------
    # Public Quantization Interface
    # ----------------------------------

    def quantize(self, weights: torch.Tensor) -> QuantizedTensor:

        if not isinstance(weights, torch.Tensor):
            raise TypeError("weights must be a torch.Tensor")

        if weights.numel() == 0:
            raise ValueError("Cannot quantize an empty tensor")

        original_shape = weights.shape
        original_dtype = weights.dtype

        quantized, scale, zero_point = self._quantize(
            weights.to(self._encoding_dtype(weights))
        )

        return QuantizedTensor(
            data=quantized,
            scale=scale,
            precision=self.precision,
            original_shape=original_shape,
            original_dtype=original_dtype,
            zero_point=zero_point,
            codebook=self.codebook(weights.device),
        )

    # ----------------------------------
    # Child Implementation
    # ----------------------------------

    @abstractmethod
    def _quantize(
        self,
        weights: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Encode float32 weights into (payload, scale, zero_point)."""

    def _encoding_dtype(self, weights: torch.Tensor) -> torch.dtype:
        """The dtype ``_quantize`` is handed its weights in.

        float32 for every format whose codes are integers or 8-bit floats:
        the codes are small, so a wider accumulator buys nothing and costs
        bandwidth. A format that stores something wider than float32 must
        override this, or the source would be narrowed before it is stored
        and the format could never be lossless.
        """

        return torch.float32

    # ----------------------------------
    # Dequantization
    # ----------------------------------

    def dequantize(
        self,
        quantized: QuantizedTensor,
    ) -> torch.Tensor:

        data = quantized.data

        # float32 is the floor for the arithmetic below, not a ceiling: a
        # float64 payload stays float64, or FP64 would lose the bits it was
        # asked to keep.
        if data.dtype is not torch.float64:
            data = data.float()

        # Affine quantization stores round(w / scale + zero_point),
        # so the zero point must be removed before rescaling.
        if quantized.zero_point is not None:
            data = data - quantized.zero_point

        if quantized.scale is not None:
            data = data * quantized.scale

        return data.reshape(quantized.original_shape).to(quantized.original_dtype)
