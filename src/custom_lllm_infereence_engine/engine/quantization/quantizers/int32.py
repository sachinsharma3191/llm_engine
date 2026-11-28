import torch

from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from .common import symmetric_quantize

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class INT32Quantizer(GranularQuantizer):
    # Q9: the code range exceeds float32's exact integers, so the shared layer
    # rounds in float64 wherever the backend provides it.
    scaling_mode = ScalingMode.SYMMETRIC
    quant_min = -(2**31 - 1)
    quant_max = 2**31 - 1
    storage_dtype = torch.int32

    def __init__(self, config=None):
        super().__init__(PrecisionType.INT32, config)

    def _quantize(self, weights):

        values, scale = symmetric_quantize(weights, 32)

        return values.to(torch.int32), scale, None
