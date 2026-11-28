import torch

from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from .common import affine_quantize

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class UINT8Quantizer(GranularQuantizer):
    # Q9: asymmetric integer codes with a per-group zero point.
    scaling_mode = ScalingMode.ASYMMETRIC
    quant_min = 0
    quant_max = 255
    storage_dtype = torch.uint8

    def __init__(self, config=None):
        super().__init__(PrecisionType.UINT8, config)

    def _quantize(self, weights):

        values, scale, zero_point = affine_quantize(
            weights,
            8,
        )

        return (
            values.to(torch.uint8),
            scale,
            zero_point,
        )
