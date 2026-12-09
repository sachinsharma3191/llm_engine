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
        # Round in float64 off MPS, as the granular path does: float32 cannot
        # hold 2**31-1, so its clamp would become 2**31 and wrap in the int32 cast.
        # MPS has no float64 and keeps float32 (documented backend limitation).
        compute = torch.float32 if weights.device.type == "mps" else torch.float64
        values, scale = symmetric_quantize(weights.to(compute), 32)

        # The scale is stored at float32 (4 bytes); its ~6e-8 rounding is far below the code error.
        return values.to(torch.int32), scale.to(torch.float32), None
