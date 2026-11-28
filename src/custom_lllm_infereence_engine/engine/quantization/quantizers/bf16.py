import torch

from .base import TemplateQuantizer
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class BF16Quantizer(TemplateQuantizer):
    def __init__(self):
        super().__init__(PrecisionType.BF16)

    def _quantize(self, weights):

        return weights.to(torch.bfloat16), None, None
