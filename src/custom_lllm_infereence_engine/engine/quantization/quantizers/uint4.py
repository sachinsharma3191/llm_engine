from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from .common import affine_quantize, pack_uint4, unpack_uint4

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
)


class UINT4Quantizer(GranularQuantizer):

    implementation = EMULATED

    # Software packing needs only the byte payload and int16 bit maths.
    storage_dtype_names = ("uint8", "int16")

    # Q9: asymmetric codes in [0, 15], packed two per byte.
    scaling_mode = ScalingMode.ASYMMETRIC
    quant_min = 0
    quant_max = 15
    nibble_packing = "unsigned"

    def __init__(self, config=None):
        super().__init__(PrecisionType.UINT4, config)

    def _quantize(self, weights):

        values, scale, zero_point = affine_quantize(
            weights,
            4,
        )

        packed = pack_uint4(values)

        return packed, scale, zero_point

    def _dequantize_legacy(self, quantized):

        values = unpack_uint4(
            quantized.data,
            quantized.num_parameters,
        )

        values = (values - quantized.zero_point.float()) * quantized.scale.float()

        return values.reshape(quantized.original_shape).to(quantized.original_dtype)
