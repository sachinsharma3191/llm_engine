"""Granularity-aware quantization, shared by every scaled format.

The point of this layer is the separation Q9 asks for: *granularity* (how a
tensor is carved into independently scaled regions) is implemented once here,
and *numerical encoding* (what a single normalized value becomes) stays with
each format.

A format joins in by declaring a few class attributes — its scaling mode, its
representable range, how it stores a code — and, for the codebook formats, two
small encode/decode hooks. No format repeats the grouping, the scale
computation, the broadcasting, the padding or the packing.

Behaviour without a config is unchanged. ``GranularQuantizer`` dispatches on
whether a config was supplied at construction (encoding) and on whether the
``QuantizedTensor`` carries a layout (decoding), so every existing call site
takes exactly the path it took before.
"""

from enum import Enum
from typing import ClassVar

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityManager,
)
from custom_lllm_infereence_engine.engine.quantization.scaling import (
    ScalingManager,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.base import (
    TemplateQuantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.common import (
    pack_int4,
    pack_uint4,
    unpack_int4,
    unpack_uint4,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)

# float32 represents integers exactly only up to 2**24, so a wider integer
# range needs a wider compute dtype to round correctly.
FLOAT32_EXACT_INTEGER_LIMIT = 2**24


class ScalingMode(str, Enum):
    """How a format turns a group of weights into codes."""

    # scale = absmax / qmax; code = round(w / scale)
    SYMMETRIC = "symmetric"

    # scale = (max - min) / (qmax - qmin); code = round(w / scale) + zero_point
    ASYMMETRIC = "asymmetric"

    # scale = absmax / largest_finite; code = narrow_float(w / scale)
    FLOAT = "float"

    # scale = absmax / largest_table_value; code = nearest_table_entry(w / scale)
    CODEBOOK = "codebook"


class GranularQuantizer(TemplateQuantizer):
    """A format that can be scaled per tensor, per channel or per group."""

    # --- what the format declares -------------------------------------

    scaling_mode: ClassVar[ScalingMode] = ScalingMode.SYMMETRIC

    # Integer modes: the inclusive code range.
    quant_min: ClassVar[int | None] = None
    quant_max: ClassVar[int | None] = None

    # Integer modes: the dtype a code is stored in, or None when packed.
    storage_dtype: ClassVar[torch.dtype | None] = None

    # "signed" / "unsigned" two-codes-per-byte packing, or None.
    nibble_packing: ClassVar[str | None] = None

    # FLOAT mode: the narrow float dtype codes are cast to.
    float_storage_dtype: ClassVar[torch.dtype | None] = None

    # FLOAT mode: the largest finite magnitude the format represents, when
    # the format knows it independently of torch.finfo.
    float_range_max: ClassVar[float | None] = None

    # CODEBOOK mode: the largest magnitude the table can express.
    codebook_max: ClassVar[float | None] = None

    def __init__(
        self,
        precision: PrecisionType,
        config: QuantizationConfig | None = None,
    ):

        super().__init__(precision)

        # None means "behave exactly as before": per-tensor, by the format's
        # own legacy encoder.
        self.config = config

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def quantize(self, weights: torch.Tensor) -> QuantizedTensor:

        if self.config is None:
            return super().quantize(weights)

        if not isinstance(weights, torch.Tensor):
            raise TypeError("weights must be a torch.Tensor")

        if weights.numel() == 0:
            raise ValueError("Cannot quantize an empty tensor")

        original_shape = weights.shape
        original_dtype = weights.dtype

        grouped, layout = GranularityManager.prepare(
            weights.float(),
            self.config,
        )

        payload, scale, zero_point = self._encode_groups(grouped, layout)

        return QuantizedTensor(
            data=payload,
            scale=scale,
            precision=self.precision,
            original_shape=original_shape,
            original_dtype=original_dtype,
            zero_point=zero_point,
            layout=layout,
            codebook=self.codebook(weights.device),
        )

    def _encode_groups(self, grouped, layout):
        """One grouped tensor in, (payload, scale, zero_point) out."""

        mode = self.scaling_mode
        scale_dtype = self.config.scale_dtype

        if mode is ScalingMode.ASYMMETRIC:

            scale, zero_point = ScalingManager.asymmetric_scale(
                grouped,
                self.quant_min,
                self.quant_max,
                layout,
                scale_dtype,
            )

            compute = self._compute_dtype(grouped)

            codes = (
                torch.round(
                    grouped.to(compute) / scale.to(compute)
                    + zero_point.to(compute)
                )
                .clamp(self.quant_min, self.quant_max)
            )

            return self._store_codes(codes), scale, zero_point

        # Every other mode is a pure magnitude scale with no offset.
        scale = ScalingManager.symmetric_scale(
            grouped,
            self._scaling_ceiling(),
            scale_dtype,
        )

        if mode is ScalingMode.SYMMETRIC:

            compute = self._compute_dtype(grouped)

            codes = torch.round(
                grouped.to(compute) / scale.to(compute)
            ).clamp(self.quant_min, self.quant_max)

            return self._store_codes(codes), scale, None

        normalized = ScalingManager.normalize(grouped, scale)

        if mode is ScalingMode.FLOAT:
            return self._encode_float(normalized), scale, None

        # CODEBOOK
        codes = self._encode_codes(normalized)

        return self._store_codes(codes), scale, None

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def dequantize(self, quantized: QuantizedTensor) -> torch.Tensor:

        if quantized.layout is None:
            return self._dequantize_legacy(quantized)

        layout = quantized.layout

        if quantized.scale.numel() != layout.num_groups:
            raise ValueError(
                "Scale count does not match the layout's group count"
            )

        codes = self._load_codes(quantized.data, layout)

        values = self._decode_groups(codes, quantized)

        restored = GranularityManager.restore(values, layout)

        return restored.to(quantized.original_dtype)

    def _decode_groups(self, codes, quantized):

        mode = self.scaling_mode

        scale = quantized.scale.float()

        if mode is ScalingMode.ASYMMETRIC:

            if quantized.zero_point is None:
                raise ValueError(
                    "An asymmetric payload requires a zero point"
                )

            return (codes - quantized.zero_point.float()) * scale

        if mode is ScalingMode.CODEBOOK:
            return self._decode_codes(codes) * scale

        # SYMMETRIC and FLOAT both store the value directly.
        return codes * scale

    def _dequantize_legacy(self, quantized: QuantizedTensor) -> torch.Tensor:
        """The format's pre-Q9 reconstruction, for payloads with no layout."""

        return TemplateQuantizer.dequantize(self, quantized)

    # ------------------------------------------------------------------
    # Code storage
    # ------------------------------------------------------------------

    def _store_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Pack to nibbles, or cast to the format's integer storage dtype."""

        if self.nibble_packing == "signed":
            return pack_int4(codes)

        if self.nibble_packing == "unsigned":
            return pack_uint4(codes)

        return codes.to(self.storage_dtype)

    def _load_codes(self, data: torch.Tensor, layout) -> torch.Tensor:
        """Undo _store_codes, back to a float (groups, group_size) tensor."""

        if self.nibble_packing == "signed":
            codes = unpack_int4(data, layout.padded_numel)

        elif self.nibble_packing == "unsigned":
            codes = unpack_uint4(data, layout.padded_numel)

        else:
            codes = self._decode_payload(data)

        return codes.reshape(layout.num_groups, layout.elements_per_group)

    # ------------------------------------------------------------------
    # Format hooks
    # ------------------------------------------------------------------

    def _encode_float(self, normalized: torch.Tensor) -> torch.Tensor:
        """FLOAT formats: normalized values -> the narrow float payload.

        The default is the backend's own cast. A format whose dtype some
        backend cannot convert overrides this with a codec that falls back
        to software, which is why the cast is a hook rather than a line in
        the pipeline above.
        """

        if self.float_storage_dtype is None:
            raise RuntimeError(
                f"{self.precision.value} is unsupported by this PyTorch version"
            )

        return normalized.to(self.float_storage_dtype)

    def _decode_payload(self, data: torch.Tensor) -> torch.Tensor:
        """Turn an unpacked payload back into float values.

        For every format that stores a number this is a widening cast. A
        format that stores *codes* in an integer dtype must override it, or
        its codes would be read as the numbers they are not.
        """

        return data.float()

    def _encode_codes(self, normalized: torch.Tensor) -> torch.Tensor:
        """CODEBOOK formats: normalized values -> table indices."""

        raise NotImplementedError(
            f"{type(self).__name__} declares CODEBOOK scaling but does not "
            "implement _encode_codes"
        )

    def _decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """CODEBOOK formats: table indices -> normalized values."""

        raise NotImplementedError(
            f"{type(self).__name__} declares CODEBOOK scaling but does not "
            "implement _decode_codes"
        )

    # ------------------------------------------------------------------
    # Numerics
    # ------------------------------------------------------------------

    def _scaling_ceiling(self) -> float:
        """The largest magnitude a code can represent, before scaling."""

        mode = self.scaling_mode

        if mode is ScalingMode.SYMMETRIC:
            return float(self.quant_max)

        if mode is ScalingMode.FLOAT:

            if self.float_range_max is not None:
                return float(self.float_range_max)

            return float(torch.finfo(self.float_storage_dtype).max)

        return float(self.codebook_max)

    def _compute_dtype(self, grouped: torch.Tensor) -> torch.dtype:
        """float64 where a code range exceeds float32's exact integers.

        INT32's range reaches 2**31, far beyond the 2**24 that float32 counts
        exactly, so rounding in float32 would quantize the codes themselves.
        MPS has no float64, so there the wider range keeps float32 and the
        extra error is a documented backend limitation.
        """

        if self.quant_max is None:
            return grouped.dtype

        if self.quant_max <= FLOAT32_EXACT_INTEGER_LIMIT:
            return grouped.dtype

        if grouped.device.type == "mps":
            return grouped.dtype

        return torch.float64

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def granularity(self):
        """The configured granularity, or None when running the legacy path."""

        return None if self.config is None else self.config.granularity

    def expected_payload_bytes(self, layout) -> int:
        """Bytes the payload occupies for a given layout."""

        if self.nibble_packing is not None:
            return (layout.padded_numel + 1) // 2

        dtype = self.float_storage_dtype or self.storage_dtype

        if dtype is None:
            raise RuntimeError(
                f"{self.precision.value} declares no payload dtype"
            )

        return layout.padded_numel * torch.empty((), dtype=dtype).element_size()
