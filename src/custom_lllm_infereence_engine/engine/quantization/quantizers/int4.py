from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from .common import symmetric_quantize, pack_int4, unpack_int4

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
)


class INT4Quantizer(GranularQuantizer):

    implementation = EMULATED

    # Software packing needs only the byte payload and int16 bit maths.
    storage_dtype_names = ("uint8", "int16")

    # Q9: symmetric codes in [-7, 7], packed two per byte as two's complement.
    scaling_mode = ScalingMode.SYMMETRIC
    quant_min = -7
    quant_max = 7
    nibble_packing = "signed"

    def __init__(self, config=None):
        super().__init__(PrecisionType.INT4, config)

    def _quantize(self, weights):

        values, scale = symmetric_quantize(weights, 4)

        packed = pack_int4(values)

        return packed, scale, None

    def _dequantize_legacy(self, quantized):

        values = unpack_int4(
            quantized.data,
            quantized.num_parameters,
        )

        values = values * quantized.scale.float()

        return values.reshape(quantized.original_shape).to(quantized.original_dtype)
