import torch

from .base import TemplateQuantizer
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class FP32Quantizer(TemplateQuantizer):
    def __init__(self):
        super().__init__(PrecisionType.FP32)

    def _quantize(self, weights):

        return weights.to(torch.float32), None, None
