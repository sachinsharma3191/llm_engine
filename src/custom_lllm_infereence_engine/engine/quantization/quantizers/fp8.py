"""FP8, converted natively where the backend can and in software where not.

Four variants, one quantizer. The numerics live in
``engine.quantization.fp8``: this class is the quantizer interface over that
codec, so the granularity pipeline and the legacy per-tensor path both get
the same conversion without knowing which backend performed it.

What changes with the backend, and what does not
-----------------------------------------------
The *payload representation* changes: a native conversion yields a tensor of
the format's own torch dtype, and a software conversion yields the identical
bytes in ``uint8``. Both are one byte per weight, and ``dequantize``
dispatches on the payload's dtype, so a payload is readable wherever it was
made.

The *values* do not change. The software encoder is round-to-nearest-even
over the same format specification, and its output is byte-identical to the
native kernel's — asserted over all 256 codes, every representable value and
every midpoint between neighbouring values, not inferred from a round trip.

None of this makes FP8 arithmetic happen. The payload is reconstructed to
float32 to be used; ``Fp8Codec.support()`` reports conversion and
computation separately for that reason.
"""

import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.fp8 import (
    SOFTWARE,
    Fp8Codec,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
    NATIVE,
)
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)

FP8_PRECISIONS = frozenset(
    {
        PrecisionType.FP8_E4M3,
        PrecisionType.FP8_E5M2,
        PrecisionType.FP8_E4M3FNUZ,
        PrecisionType.FP8_E5M2FNUZ,
    }
)


class FP8Quantizer(GranularQuantizer):

    # Q9: a per-group magnitude scale, then a conversion into the FP8
    # format. Which format, and by which backend, is per instance and per
    # device.
    scaling_mode = ScalingMode.FLOAT

    # The payload is one byte per weight either way, so byte accounting does
    # not depend on which backend ran.
    storage_dtype = torch.uint8

    # Storage needs only uint8, which every backend has: a device without
    # FP8 conversion kernels is served by the software codec rather than
    # reported as unable to hold the format.
    storage_dtype_names = ("uint8",)

    def __init__(
        self,
        precision=PrecisionType.FP8_E4M3,
        config=None,
    ):
        if precision not in FP8_PRECISIONS:
            raise ValueError(f"Invalid FP8 precision: {precision}")

        super().__init__(precision, config)

        self.codec = Fp8Codec(precision)

        self.float_storage_dtype = precision.dtype

        # From the format specification, so the scaling ceiling is known on
        # a backend whose torch.finfo entry cannot be reached.
        self.float_range_max = self.codec.format.max_finite

    # ------------------------------------------------------------------
    # Backend reporting
    # ------------------------------------------------------------------

    @property
    def has_software_conversion(self) -> bool:
        """Always True: the codec can convert on any backend."""

        return True

    def implementation_for(self, device: torch.device) -> str:
        """"native" or "emulated" for this device specifically."""

        if self.codec.backend_name(device) == SOFTWARE:
            return EMULATED

        return NATIVE

    def support(self, device: torch.device):
        """The per-level support report for this format on this device."""

        return self.codec.support(device)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _quantize(self, weights):
        """The legacy per-tensor path: a direct conversion, no scaling."""

        return self.codec.encode(weights), None, None

    def _encode_float(self, normalized):

        return self.codec.encode(normalized)

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def _decode_payload(self, data):

        return self.codec.decode(data)

    def _dequantize_legacy(self, quantized):

        values = self.codec.decode(quantized.data)

        return values.reshape(quantized.original_shape).to(
            quantized.original_dtype
        )
