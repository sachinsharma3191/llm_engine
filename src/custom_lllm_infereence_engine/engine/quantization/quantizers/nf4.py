"""NF4: 4-bit NormalFloat with block-wise scales.

The codebook is the NF4 table from QLoRA: 16 levels placed at the quantiles of
a standard normal rather than at uniform intervals, which is what makes it
better than linear INT4 for weights that are approximately Gaussian.

Each block of ``block_size`` values is normalized by its own absolute maximum,
mapped to the nearest codebook entry, and the resulting indices are packed two
per byte. The payload is half a byte per parameter plus one scale per block.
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

DEFAULT_BLOCK_SIZE = 64


class NF4Quantizer(GranularQuantizer):

    # Q9: the NF4 table over a per-group magnitude scale. The legacy path
    # keeps its own block_size blocking; a config routes through the
    # shared granularity layer instead.
    scaling_mode = ScalingMode.CODEBOOK
    codebook_max = 1.0
    nibble_packing = "unsigned"

    implementation = EMULATED

    # Software packing needs only the byte payload and the int16 bit maths.
    storage_dtype_names = ("uint8", "int16")

    # NF4 levels: normal-distribution quantiles, ascending, with 0 included.
    CODEBOOK = [
        -1.0,
        -0.6961928,
        -0.52507305,
        -0.39491749,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0.0,
        0.07958030,
        0.16093020,
        0.24611230,
        0.33791524,
        0.44070983,
        0.56261700,
        0.72295684,
        1.0,
    ]

    # Per-device lookup tables, shared by every instance: the registry hands
    # out a fresh quantizer per call, and rebuilding these would allocate on
    # every quantize and dequantize. The codebook does not depend on
    # block_size, so one table per device serves all configurations.
    _TABLES: ClassVar[dict[torch.device, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __init__(
        self,
        block_size: int = DEFAULT_BLOCK_SIZE,
        config=None,
    ):

        super().__init__(PrecisionType.NF4, config)

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.block_size = block_size

    # ------------------------------------------------------------------
    # Lookup tables
    # ------------------------------------------------------------------

    def _device_tables(self, device):
        """(codebook, boundaries) for this device, built on first use."""

        cached = NF4Quantizer._TABLES.get(device)

        if cached is not None:
            return cached

        codebook = torch.tensor(
            self.CODEBOOK,
            dtype=torch.float32,
            device=device,
        )

        # The codebook is ascending, so midpoints turn nearest-neighbour
        # search into one bucketize instead of an (n, block, 16) distance
        # tensor and an argmin over it.
        boundaries = (codebook[:-1] + codebook[1:]) / 2

        cached = (codebook, boundaries)

        NF4Quantizer._TABLES[device] = cached

        return cached

    def codebook(self, device):

        return self._device_tables(device)[0]

    # ------------------------------------------------------------------
    # Blocking
    # ------------------------------------------------------------------

    def _to_blocks(self, flat):
        """Reshape to (blocks, block_size), zero-padding a partial tail."""

        remainder = flat.numel() % self.block_size

        if remainder:
            flat = torch.nn.functional.pad(
                flat,
                (0, self.block_size - remainder),
            )

        return flat.reshape(-1, self.block_size)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def _quantize(self, weights):

        _codebook, boundaries = self._device_tables(weights.device)

        blocks = self._to_blocks(weights.reshape(-1))

        scales = blocks.abs().amax(dim=1)

        # An all-zero block would divide by zero; its values all encode to the
        # codebook's exact zero either way.
        safe_scales = torch.where(
            scales == 0,
            torch.ones_like(scales),
            scales,
        )

        normalized = blocks / safe_scales.unsqueeze(1)

        indices = torch.bucketize(normalized.reshape(-1), boundaries)

        packed = pack_uint4(indices)

        return packed, safe_scales, None

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def _dequantize_legacy(self, quantized):

        codebook = self._device_tables(quantized.data.device)[0]

        scales = quantized.scale

        blocks = scales.numel()

        # Derived from the payload, not from self.block_size: a tensor
        # quantized by a differently configured instance must still decode,
        # and two 4-bit codes share each stored byte.
        block_size = quantized.data.numel() * 2 // blocks

        indices = unpack_uint4(
            quantized.data,
            blocks * block_size,
        ).long()

        values = codebook[indices].reshape(blocks, block_size)

        # scales is already float32; .float() here would be a no-op.
        values = values * scales.unsqueeze(1)

        return (
            values.reshape(-1)[: quantized.num_parameters]
            .reshape(quantized.original_shape)
            .to(quantized.original_dtype)
        )

    # ------------------------------------------------------------------
    # Codebook hooks for the shared granular pipeline
    # ------------------------------------------------------------------

    def _encode_codes(self, normalized):

        _codebook, boundaries = self._device_tables(normalized.device)

        # contiguous(): see the note in fp4._encode_codes.
        return torch.bucketize(normalized.contiguous(), boundaries)

    def _decode_codes(self, codes):

        codebook = self._device_tables(codes.device)[0]

        return codebook[codes.long()]
