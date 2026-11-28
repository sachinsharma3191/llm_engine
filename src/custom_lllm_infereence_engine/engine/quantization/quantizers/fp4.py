"""FP4 E2M1 with genuine packed 4-bit storage.

torch defines ``float4_e2m1fn_x2`` but ships no conversion kernel for it on
either the CPU or the MPS backend, so this quantizer encodes E2M1 in software
and packs two codes per byte. The payload is therefore half a byte per
parameter, not one int8 per parameter.

E2M1 layout, 4 bits: 1 sign, 2 exponent, 1 mantissa.

    code = sign << 3 | exponent << 1 | mantissa

    exponent 0, mantissa 0 -> +-0            (zero)
    exponent 0, mantissa 1 -> +-0.5          (subnormal)
    exponent e, mantissa m -> +-2^(e-1) * (1 + m/2)

which gives the 15 distinct magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 in both
signs (+0 and -0 share a value, so there are 16 codes for 15 values).
"""

from typing import ClassVar

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)

from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
)

from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from .common import pack_uint4, unpack_uint4


class FP4Quantizer(GranularQuantizer):

    # Q9: the E2M1 table over a per-group magnitude scale.
    scaling_mode = ScalingMode.CODEBOOK
    codebook_max = 6.0
    nibble_packing = "unsigned"

    implementation = EMULATED

    # Software packing needs only the byte payload and the int16 bit maths.
    storage_dtype_names = ("uint8", "int16")

    # Nibble code -> value. Index is the 4-bit code, so code 8 is -0.
    DECODE = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]

    # The 15 distinct values, ascending, and the code each one encodes to.
    # Ascending order is what lets encoding use a single bucketize.
    VALUES = [
        -6.0,
        -4.0,
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
    ]

    CODES = [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7]

    MAX_MAGNITUDE = 6.0

    # Per-device lookup tables, shared by every instance: the registry hands
    # out a fresh quantizer per call and these must not be rebuilt each time.
    _TABLES: ClassVar[dict[torch.device, tuple[torch.Tensor, ...]]] = {}

    def __init__(self, config=None):

        super().__init__(PrecisionType.FP4_E2M1, config)

    # ------------------------------------------------------------------
    # Lookup tables
    # ------------------------------------------------------------------

    def _device_tables(self, device):
        """(decode, boundaries, codes) for this device, built on first use."""

        cached = FP4Quantizer._TABLES.get(device)

        if cached is not None:
            return cached

        decode = torch.tensor(self.DECODE, dtype=torch.float32, device=device)

        values = torch.tensor(self.VALUES, dtype=torch.float32, device=device)

        # Midpoints between neighbouring values: bucketize against these
        # maps each input to its nearest representable value in one pass.
        boundaries = (values[:-1] + values[1:]) / 2

        codes = torch.tensor(self.CODES, dtype=torch.uint8, device=device)

        cached = (decode, boundaries, codes)

        FP4Quantizer._TABLES[device] = cached

        return cached

    def codebook(self, device):

        return self._device_tables(device)[0]

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _quantize(self, weights):

        _decode, boundaries, codes = self._device_tables(weights.device)

        max_value = weights.abs().max()

        # The largest magnitude maps onto E2M1's largest value.
        scale = torch.where(
            max_value == 0,
            torch.ones_like(max_value),
            max_value / self.MAX_MAGNITUDE,
        )

        normalized = (weights / scale).clamp(
            -self.MAX_MAGNITUDE,
            self.MAX_MAGNITUDE,
        )

        indices = torch.bucketize(normalized.reshape(-1), boundaries)

        packed = pack_uint4(codes[indices])

        return packed, scale, None

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def _dequantize_legacy(self, quantized):

        decode = self._device_tables(quantized.data.device)[0]

        codes = unpack_uint4(
            quantized.data,
            quantized.num_parameters,
        ).long()

        values = decode[codes]

        if quantized.scale is not None:
            values = values * quantized.scale

        return values.reshape(quantized.original_shape).to(quantized.original_dtype)

    # ------------------------------------------------------------------
    # Codebook hooks for the shared granular pipeline
    # ------------------------------------------------------------------

    def _encode_codes(self, normalized):

        _decode, boundaries, codes = self._device_tables(normalized.device)

        # contiguous(): bucketize copies a non-contiguous input anyway,
        # and doing it explicitly keeps the copy off the warning path.
        return codes[torch.bucketize(normalized.contiguous(), boundaries)]

    def _decode_codes(self, codes):

        decode = self._device_tables(codes.device)[0]

        return decode[codes.long()]
