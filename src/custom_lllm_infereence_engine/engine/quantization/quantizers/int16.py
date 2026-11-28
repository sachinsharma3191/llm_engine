import torch


from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.common import (
    symmetric_quantize,
)


class INT16Quantizer(GranularQuantizer):
    # Q9: symmetric integer codes in a native torch dtype.
    scaling_mode = ScalingMode.SYMMETRIC
    quant_min = -32767
    quant_max = 32767
    storage_dtype = torch.int16

    def __init__(self, config=None):
        super().__init__(PrecisionType.INT16, config)

    def _quantize(self, weights):

        values, scale = symmetric_quantize(weights, 16)

        return values.to(torch.int16), scale, None
