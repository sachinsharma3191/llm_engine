from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
)
from .quantizers.bf16 import BF16Quantizer
from .quantizers.fp16 import FP16Quantizer
from .quantizers.fp32 import FP32Quantizer
from .quantizers.fp4 import FP4Quantizer
from .quantizers.fp64 import FP64Quantizer
from .quantizers.fp8 import FP8Quantizer
from .quantizers.int16 import INT16Quantizer
from .quantizers.int32 import INT32Quantizer
from .quantizers.int4 import INT4Quantizer
from .quantizers.int8 import INT8Quantizer
from .quantizers.nf4 import NF4Quantizer
from .quantizers.uint4 import UINT4Quantizer
from .quantizers.uint8 import UINT8Quantizer


class QuantizerRegistry:
    _quantizers = {
        PrecisionType.FP64: FP64Quantizer,
        PrecisionType.FP32: FP32Quantizer,
        PrecisionType.FP16: FP16Quantizer,
        PrecisionType.BF16: BF16Quantizer,
        PrecisionType.FP4_E2M1: FP4Quantizer,
        PrecisionType.NF4: NF4Quantizer,
        PrecisionType.INT16: INT16Quantizer,
        PrecisionType.INT32: INT32Quantizer,
        PrecisionType.INT8: INT8Quantizer,
        PrecisionType.INT4: INT4Quantizer,
        PrecisionType.UINT8: UINT8Quantizer,
        PrecisionType.UINT4: UINT4Quantizer,
    }

    @classmethod
    def get(cls, precision, config=None):
        """Build the quantizer for a precision.

        ``config`` requests a quantization granularity. Omitting it preserves
        the pre-Q9 behaviour exactly: a per-tensor scale produced by the
        format's own encoder.

        The direct-conversion float formats (FP64, FP32, FP16, BF16) store the
        value itself and have no scale to vary, so asking them for a
        granularity is rejected rather than silently ignored.
        """

        # Coerce first: a raw string would otherwise reach FP8Quantizer as the
        # precision and leave it without .dtype or .bits.
        precision = PrecisionType(precision)

        fp8_types = {
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP8_E4M3FNUZ,
            PrecisionType.FP8_E5M2FNUZ,
        }

        if precision in fp8_types:
            return FP8Quantizer(precision, config)

        quantizer = cls._quantizers.get(precision)

        if quantizer is None:
            raise NotImplementedError(f"No quantizer for {precision}")

        if config is None:
            return quantizer()

        if not issubclass(quantizer, GranularQuantizer):
            raise ValueError(
                f"{precision.value} is a direct conversion format and does "
                "not support quantization granularity"
            )

        return quantizer(config=config)

    @classmethod
    def supports_granularity(cls, precision) -> bool:
        """Whether this precision can be scaled per channel or per group."""

        precision = PrecisionType(precision)

        return issubclass(type(cls.get(precision)), GranularQuantizer)
