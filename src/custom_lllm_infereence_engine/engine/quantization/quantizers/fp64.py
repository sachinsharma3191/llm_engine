import torch

from .base import TemplateQuantizer
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class FP64Quantizer(TemplateQuantizer):
    """Widening passthrough to float64.

    The only format in the package that stores something wider than
    float32, so it is the only one that overrides the encoding dtype: were
    its weights handed over as float32 first, a float64 source would be
    narrowed on the way in and the "lossless" claim would be false.
    """

    def __init__(self):
        super().__init__(PrecisionType.FP64)

    def _encoding_dtype(self, weights):

        return torch.float64

    def _quantize(self, weights):

        return weights.to(torch.float64), None, None
