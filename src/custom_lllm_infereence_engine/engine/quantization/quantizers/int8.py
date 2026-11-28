import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.common import (
    symmetric_quantize,
)


class INT8Quantizer(GranularQuantizer):
    # Q9: symmetric integer codes in a native torch dtype.
    scaling_mode = ScalingMode.SYMMETRIC
    quant_min = -127
    quant_max = 127
    storage_dtype = torch.int8

    def __init__(self, config=None):
        super().__init__(PrecisionType.INT8, config)

    def _quantize(self, weights):
        values, scale = symmetric_quantize(weights, 8)

        return values.to(torch.int8), scale, None
