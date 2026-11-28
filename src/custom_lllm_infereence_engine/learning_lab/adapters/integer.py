"""Integer quantization, with the intermediates the engine computes silently.

Reuses the engine throughout. The scale and zero point are produced by
``quantizers.common.symmetric_quantize`` and ``affine_quantize`` — the very
functions the quantizers call — and the codes come from the quantizer itself,
so the conventions cannot drift from the implementation. What this module
adds is the *exposure*: which integer each weight became, what it decodes
back to, and where the error came from.

Why the conventions are read rather than written
------------------------------------------------
Every bound below comes from the quantizer class: ``quant_min``,
``quant_max``, ``storage_dtype`` and ``nibble_packing`` are class attributes,
so a lesson about INT4 says [-7, 7] because the engine says [-7, 7], not
because -7 was typed here. That matters: INT8's range is [-127, 127] rather
than [-128, 127], which is a deliberate engine choice to keep the range
symmetric, and a lesson that assumed the textbook two's-complement range
would contradict the code it claims to explain.

The two scaling modes
---------------------
**Symmetric** maps the largest magnitude onto the largest code and keeps zero
at code zero. One number per group, no offset, and a weight distribution that
is not centred wastes half the range.

**Asymmetric** maps the actual minimum and maximum onto the full code range,
which needs a second number per group — the zero point — to say which code
means zero. It uses the range better and costs more metadata.
"""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granular import (
    ScalingMode,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.common import (
    affine_quantize,
    pack_int4,
    pack_uint4,
    symmetric_quantize,
    unpack_int4,
    unpack_uint4,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.learning_lab.adapters.derivations import (
    Derivation,
    DerivationStep,
    _Builder,
)

# The formats this module covers: integer codes with a scale.
INTEGER_PRECISIONS: tuple[PrecisionType, ...] = (
    PrecisionType.INT8,
    PrecisionType.UINT8,
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.INT16,
    PrecisionType.INT32,
)


@dataclass(frozen=True)
class IntegerFormat:
    """An integer format, described from the engine's own quantizer."""

    precision: PrecisionType
    label: str

    scaling_mode: ScalingMode

    quant_min: int
    quant_max: int

    bits: int

    # The torch dtype a code is stored in, or None when codes are packed.
    storage_dtype: torch.dtype | None

    # "signed", "unsigned" or None.
    nibble_packing: str | None

    implementation: str

    @property
    def is_symmetric(self) -> bool:
        return self.scaling_mode is ScalingMode.SYMMETRIC

    @property
    def code_count(self) -> int:
        return self.quant_max - self.quant_min + 1

    @property
    def is_packed(self) -> bool:
        return self.nibble_packing is not None

    @property
    def bytes_per_code(self) -> float:
        return 0.5 if self.is_packed else self.bits / 8

    @property
    def range_note(self) -> str:

        if not self.is_symmetric:
            return (
                f"Codes run from {self.quant_min} to {self.quant_max}, the "
                f"full unsigned range of {self.bits} bits."
            )

        two_complement_min = -(1 << (self.bits - 1))

        if self.quant_min == two_complement_min:
            return (
                f"Codes run from {self.quant_min} to {self.quant_max}, the "
                f"full two's-complement range."
            )

        return (
            f"Codes run from {self.quant_min} to {self.quant_max}, not down "
            f"to {two_complement_min}. The engine gives up the most negative "
            f"code to keep the range symmetric about zero: with "
            f"{self.quant_min} and {self.quant_max} equidistant, one scale "
            f"serves both signs and zero maps exactly to code 0. Keeping "
            f"{two_complement_min} would buy one extra code at the cost of "
            f"either a biased scale or an asymmetry the dequantizer would "
            f"have to correct."
        )

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "label": self.label,
            "scaling_mode": self.scaling_mode.value,
            "is_symmetric": self.is_symmetric,
            "quant_min": self.quant_min,
            "quant_max": self.quant_max,
            "code_count": self.code_count,
            "bits": self.bits,
            "storage_dtype": (
                str(self.storage_dtype) if self.storage_dtype else None
            ),
            "nibble_packing": self.nibble_packing,
            "is_packed": self.is_packed,
            "bytes_per_code": self.bytes_per_code,
            "implementation": self.implementation,
            "range_note": self.range_note,
            "needs_zero_point": not self.is_symmetric,
            "provenance": (
                "read from the engine's quantizer class attributes "
                "(quant_min, quant_max, storage_dtype, nibble_packing)"
            ),
        }


def integer_format(precision) -> IntegerFormat:
    """Describe an integer format by inspecting the engine's quantizer."""

    precision = PrecisionType(precision)

    if precision not in INTEGER_PRECISIONS:
        raise ValueError(
            f"{precision.value} is not an integer quantization format. This "
            f"module covers "
            f"{', '.join(p.value for p in INTEGER_PRECISIONS)}."
        )

    quantizer = QuantizerRegistry.get(precision)

    labels = {
        PrecisionType.INT8: "INT8 (symmetric)",
        PrecisionType.UINT8: "UINT8 (asymmetric)",
        PrecisionType.INT4: "INT4 (symmetric, packed)",
        PrecisionType.UINT4: "UINT4 (asymmetric, packed)",
        PrecisionType.INT16: "INT16 (symmetric)",
        PrecisionType.INT32: "INT32 (symmetric)",
    }

    return IntegerFormat(
        precision=precision,
        label=labels[precision],
        scaling_mode=quantizer.scaling_mode,
        quant_min=quantizer.quant_min,
        quant_max=quantizer.quant_max,
        bits=precision.bits,
        storage_dtype=quantizer.storage_dtype,
        nibble_packing=quantizer.nibble_packing,
        implementation=quantizer.implementation,
    )


def available_formats() -> list[dict]:

    return [
        integer_format(precision).as_dict()
        for precision in INTEGER_PRECISIONS
    ]


# ---------------------------------------------------------------------------
# The step-by-step derivation
# ---------------------------------------------------------------------------

def quantize_derivation(
    precision,
    weights: torch.Tensor,
) -> Derivation:
    """Walk from a tensor to its integer codes, one intermediate at a time.

    The scale and the codes are the engine's: this calls the same
    ``symmetric_quantize`` or ``affine_quantize`` the quantizer calls, then
    explains what came back. Nothing is recomputed, so nothing can disagree.
    """

    spec = integer_format(precision)

    limits.validate_detail_request(weights.numel())

    flat = weights.detach().float().reshape(-1)

    builder = _Builder()

    builder.add(
        title="The weights to quantize",
        explanation=(
            f"{flat.numel()} values. Quantization replaces each with an "
            f"integer code in [{spec.quant_min}, {spec.quant_max}] plus a "
            f"shared scale, so the storage cost falls from "
            f"{flat.element_size()} bytes per weight to "
            f"{spec.bytes_per_code} plus the metadata."
        ),
        formula=None,
        substitution=None,
        result=f"{flat.numel()} weights",
        values=numbers.tensor_values(flat, limit=limits.MAX_DETAIL_ELEMENTS),
    )

    builder.add(
        title="The code range comes from the format",
        explanation=spec.range_note,
        formula=r"q \in [q_{\min}, q_{\max}]",
        substitution=(
            rf"q \in [{spec.quant_min}, {spec.quant_max}] \quad "
            rf"({spec.code_count} \text{{ codes}})"
        ),
        result=f"[{spec.quant_min}, {spec.quant_max}]",
        quant_min=spec.quant_min,
        quant_max=spec.quant_max,
    )

    if spec.is_symmetric:
        codes, scale, zero_point = _symmetric_steps(builder, spec, flat)

    else:
        codes, scale, zero_point = _asymmetric_steps(builder, spec, flat)

    # --- storage -------------------------------------------------------
    _storage_step(builder, spec, codes)

    # --- reconstruction ------------------------------------------------
    reconstructed = _dequantize_steps(
        builder, spec, codes, scale, zero_point
    )

    # --- error ---------------------------------------------------------
    error = (flat - reconstructed).abs()

    builder.add(
        title="The error this introduced",
        explanation=(
            "Each weight's error is the distance between what was asked for "
            "and what the code decodes to. It is bounded by half the scale: "
            "rounding to the nearest multiple of the scale cannot be wrong "
            "by more than half of one."
        ),
        formula=r"\varepsilon_i = |w_i - \hat{w}_i| \leq \tfrac{s}{2}",
        substitution=(
            rf"\max_i \varepsilon_i = {error.max().item()!r} \leq "
            rf"\frac{{{scale.max().item()!r}}}{{2}} = "
            rf"{scale.max().item() / 2!r}"
        ),
        result=f"max error {error.max().item()!r}",
        errors=numbers.tensor_values(error, limit=limits.MAX_DETAIL_ELEMENTS),
        max_error=numbers.number(error.max()).as_dict(),
        mean_error=numbers.number(error.mean()).as_dict(),
        half_scale=numbers.number(scale.max() / 2).as_dict(),
        within_bound=bool((error <= scale.max() / 2 + 1e-6).all().item()),
    )

    return Derivation(
        topic="integer_quantize",
        title=f"Quantizing {flat.numel()} weights to {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{flat.numel()} weights became {spec.code_count}-level integer "
            f"codes with a maximum error of {error.max().item()!r}, which is "
            f"within the half-scale bound of {scale.max().item() / 2!r}."
        ),
        value=numbers.number(error.max()).as_dict(),
        assumptions=(
            "Round-to-nearest, as the engine's torch.round does.",
            "Per-tensor scaling: one scale for every weight shown. The "
            "granularity module covers per-channel and group-wise.",
            "The scale and codes are produced by the engine's own "
            "symmetric_quantize / affine_quantize, not recomputed here.",
        ),
        limitations=(
            "No backend here performs integer matrix multiplication on these "
            "codes. They are decoded to float32 before use, so this shows a "
            "storage saving and not a speed-up.",
        ),
        verification=_verify_against_quantizer(spec, weights, reconstructed),
    )


def _symmetric_steps(builder: _Builder, spec: IntegerFormat, flat):
    """The symmetric path, using the engine's own function."""

    absmax = flat.abs().max()

    builder.add(
        title="Find the largest magnitude",
        explanation=(
            "A symmetric scale is decided entirely by the largest magnitude "
            "in the group. Every other weight is irrelevant to it, which is "
            "the vulnerability the outlier module explores: one large value "
            "sets the scale for all its neighbours."
        ),
        formula=r"\alpha = \max_i |w_i|",
        substitution=rf"\alpha = {absmax.item()!r}",
        result=repr(absmax.item()),
        absolute_maximum=numbers.number(absmax).as_dict(),
    )

    builder.add(
        title="Divide the magnitude across the codes",
        explanation=(
            f"The scale is how much one code step is worth. Mapping the "
            f"largest magnitude onto the largest code "
            f"{spec.quant_max} gives it directly. If the largest magnitude "
            f"is zero the engine substitutes a scale of 1, because dividing "
            f"by zero would produce NaN for every weight."
        ),
        formula=r"s = \frac{\alpha}{q_{\max}}",
        substitution=(
            rf"\frac{{{absmax.item()!r}}}{{{spec.quant_max}}} = "
            rf"{(absmax / spec.quant_max).item()!r}"
        ),
        result=repr((absmax / spec.quant_max).item()),
        scale=numbers.number(absmax / spec.quant_max).as_dict(),
    )

    # The engine's own computation.
    codes, scale = symmetric_quantize(flat, spec.bits)

    builder.add(
        title="Divide, round, and clip",
        explanation=(
            f"Each weight over the scale gives a real number; rounding it "
            f"gives the code. The clip matters at the extremes: rounding can "
            f"push the largest magnitude one past {spec.quant_max}, and a "
            f"code outside the range would not fit in the storage. This step "
            f"is where the information is lost, and it is irreversible."
        ),
        formula=(
            r"q_i = \operatorname{clip}\left("
            r"\operatorname{round}\left(\frac{w_i}{s}\right), "
            r"q_{\min}, q_{\max}\right)"
        ),
        substitution=(
            rf"\operatorname{{round}}\left(\frac{{w_i}}"
            rf"{{{scale.item()!r}}}\right) \text{{ clipped to }} "
            rf"[{spec.quant_min}, {spec.quant_max}]"
        ),
        result=f"{codes.numel()} codes",
        codes=[int(code) for code in codes.reshape(-1).tolist()][
            : limits.MAX_DETAIL_ELEMENTS
        ],
        unclipped=numbers.tensor_values(
            flat / scale, limit=limits.MAX_DETAIL_ELEMENTS
        ),
        clipped_count=int(
            ((flat / scale).round() != codes.reshape(-1)).sum().item()
        ),
        scale=numbers.number(scale).as_dict(),
        source="engine.quantization.quantizers.common.symmetric_quantize",
    )

    return codes.reshape(-1), scale, None


def _asymmetric_steps(builder: _Builder, spec: IntegerFormat, flat):
    """The asymmetric path, using the engine's own function."""

    minimum = flat.min()
    maximum = flat.max()

    clamped_min = minimum.clamp(max=0.0)
    clamped_max = maximum.clamp(min=0.0)

    builder.add(
        title="Find the actual range",
        explanation=(
            "An asymmetric scale uses both ends of the distribution, so it "
            "needs the minimum as well as the maximum. This is where it beats "
            "a symmetric scale on data that is not centred on zero: a tensor "
            "whose weights all sit in [2, 3] wastes nothing here and wastes "
            "two thirds of the symmetric range."
        ),
        formula=r"[\beta, \alpha] = [\min_i w_i, \max_i w_i]",
        substitution=(
            rf"[{minimum.item()!r}, {maximum.item()!r}]"
        ),
        result=f"[{minimum.item()!r}, {maximum.item()!r}]",
        minimum=numbers.number(minimum).as_dict(),
        maximum=numbers.number(maximum).as_dict(),
    )

    builder.add(
        title="Force the range to include zero",
        explanation=(
            "The engine clamps the minimum to at most 0 and the maximum to "
            "at least 0, so the represented range always contains zero. "
            "Without this a tensor entirely in [2, 3] would have a zero "
            "point outside the code range, the clip would pin it to an end, "
            "and the offset would be lost. This matches the convention "
            "PyTorch and TFLite use."
        ),
        formula=(
            r"\beta' = \min(\beta, 0), \quad \alpha' = \max(\alpha, 0)"
        ),
        substitution=(
            rf"[{clamped_min.item()!r}, {clamped_max.item()!r}]"
        ),
        result=f"[{clamped_min.item()!r}, {clamped_max.item()!r}]",
        clamped_minimum=numbers.number(clamped_min).as_dict(),
        clamped_maximum=numbers.number(clamped_max).as_dict(),
        changed=bool(
            (clamped_min != minimum).item() or (clamped_max != maximum).item()
        ),
    )

    builder.add(
        title="Spread the range over the codes",
        explanation=(
            f"The scale is the width of the range divided by the number of "
            f"code *steps*, which is {spec.quant_max} rather than "
            f"{spec.code_count}: there are {spec.code_count} codes but only "
            f"{spec.quant_max} gaps between them."
        ),
        formula=r"s = \frac{\alpha' - \beta'}{q_{\max} - q_{\min}}",
        substitution=(
            rf"\frac{{{clamped_max.item()!r} - {clamped_min.item()!r}}}"
            rf"{{{spec.quant_max}}} = "
            rf"{((clamped_max - clamped_min) / spec.quant_max).item()!r}"
        ),
        result=repr(((clamped_max - clamped_min) / spec.quant_max).item()),
    )

    codes, scale, zero_point = affine_quantize(flat, spec.bits)

    builder.add(
        title="Find the zero point",
        explanation=(
            "The zero point is the code that means exactly zero. Since the "
            "codes are unsigned and the range may be negative, the offset is "
            "minus the minimum over the scale, rounded to an integer and "
            "clipped into the range. Rounding it matters: a fractional zero "
            "point would mean exact zero was not representable, and zero "
            "appears in weights often enough for that to show."
        ),
        formula=(
            r"z = \operatorname{clip}\left("
            r"\operatorname{round}\left(\frac{-\beta'}{s}\right), "
            r"q_{\min}, q_{\max}\right)"
        ),
        substitution=(
            rf"\operatorname{{round}}\left("
            rf"\frac{{{(-clamped_min).item()!r}}}{{{scale.item()!r}}}"
            rf"\right) = {int(zero_point.item())}"
        ),
        result=str(int(zero_point.item())),
        zero_point=int(zero_point.item()),
        scale=numbers.number(scale).as_dict(),
        decodes_to=numbers.number(
            (zero_point - zero_point) * scale
        ).as_dict(),
    )

    builder.add(
        title="Divide, offset, round, and clip",
        explanation=(
            "Each weight over the scale, plus the zero point, rounded and "
            "clipped. The offset is what lets an unsigned code carry a "
            "negative value."
        ),
        formula=(
            r"q_i = \operatorname{clip}\left("
            r"\operatorname{round}\left(\frac{w_i}{s} + z\right), "
            r"q_{\min}, q_{\max}\right)"
        ),
        substitution=(
            rf"\operatorname{{round}}\left(\frac{{w_i}}"
            rf"{{{scale.item()!r}}} + {int(zero_point.item())}\right)"
        ),
        result=f"{codes.numel()} codes",
        codes=[int(code) for code in codes.reshape(-1).tolist()][
            : limits.MAX_DETAIL_ELEMENTS
        ],
        source="engine.quantization.quantizers.common.affine_quantize",
    )

    return codes.reshape(-1), scale, zero_point


def _storage_step(builder: _Builder, spec: IntegerFormat, codes) -> None:
    """How the codes are actually held, including nibble packing."""

    if not spec.is_packed:

        builder.add(
            title=f"Store the codes as {spec.storage_dtype}",
            explanation=(
                f"Each code fits in one {spec.storage_dtype} element, so the "
                f"payload is {codes.numel()} x "
                f"{torch.empty((), dtype=spec.storage_dtype).element_size()} "
                f"bytes. The codes are *not* numbers to be read: code 64 is "
                f"whatever 64 times the scale happens to be."
            ),
            formula=None,
            substitution=None,
            result=f"{codes.numel()} x {spec.storage_dtype}",
            payload_bytes=codes.numel()
            * torch.empty((), dtype=spec.storage_dtype).element_size(),
        )

        return

    packer = pack_int4 if spec.nibble_packing == "signed" else pack_uint4

    packed = packer(codes)

    builder.add(
        title="Pack two codes into each byte",
        explanation=(
            f"A {spec.bits}-bit code wastes half a byte if stored in one, so "
            f"two codes share a byte: the first in the low nibble, the "
            f"second in the high nibble. "
            + (
                "Signed codes are converted to 4-bit two's complement first, "
                "so -7 becomes 0b1001 and the sign survives the round trip."
                if spec.nibble_packing == "signed"
                else "The codes are already unsigned, so they pack directly."
            )
            + f" {codes.numel()} codes therefore occupy {packed.numel()} "
            f"bytes rather than {codes.numel()}."
        ),
        formula=r"\text{byte} = q_{2k} \;|\; (q_{2k+1} \ll 4)",
        substitution=(
            rf"{codes.numel()} \text{{ codes}} \rightarrow "
            rf"{packed.numel()} \text{{ bytes}}"
        ),
        result=f"{packed.numel()} bytes",
        payload_bytes=packed.numel(),
        packed_preview=[int(byte) for byte in packed.tolist()[:64]],
        packed_bits=[
            format(int(byte), "08b") for byte in packed.tolist()[:32]
        ],
        odd_count=codes.numel() % 2 == 1,
        padding_note=(
            "An odd number of codes leaves the last byte's high nibble "
            "unused; the engine pads it with zero and records the original "
            "count so unpacking can drop it."
            if codes.numel() % 2
            else None
        ),
        source=(
            f"engine.quantization.quantizers.common."
            f"{'pack_int4' if spec.nibble_packing == 'signed' else 'pack_uint4'}"
        ),
    )


def _dequantize_steps(
    builder: _Builder,
    spec: IntegerFormat,
    codes,
    scale,
    zero_point,
) -> torch.Tensor:
    """Reconstruct, and say why the inverse has the shape it has."""

    if zero_point is None:

        reconstructed = codes.float() * scale

        builder.add(
            title="Reconstruct by multiplying",
            explanation=(
                "The symmetric inverse is a single multiply. Nothing is "
                "recovered that the rounding threw away: the reconstruction "
                "lands on the nearest multiple of the scale, and the "
                "difference from the original is the quantization error."
            ),
            formula=r"\hat{w}_i = q_i \times s",
            substitution=rf"q_i \times {scale.item()!r}",
            result=f"{reconstructed.numel()} values",
            values=numbers.tensor_values(
                reconstructed, limit=limits.MAX_DETAIL_ELEMENTS
            ),
        )

        return reconstructed

    reconstructed = (codes.float() - zero_point) * scale

    builder.add(
        title="Reconstruct by subtracting the offset, then multiplying",
        explanation=(
            "The asymmetric inverse subtracts the zero point *before* "
            "scaling, not after. Getting this the wrong way round is a real "
            "bug: it produces values offset by the zero point times the "
            "scale, which for a 255-level code can be larger than the data."
        ),
        formula=r"\hat{w}_i = (q_i - z) \times s",
        substitution=(
            rf"(q_i - {int(zero_point.item())}) \times {scale.item()!r}"
        ),
        result=f"{reconstructed.numel()} values",
        values=numbers.tensor_values(
            reconstructed, limit=limits.MAX_DETAIL_ELEMENTS
        ),
    )

    return reconstructed


def _verify_against_quantizer(
    spec: IntegerFormat,
    weights: torch.Tensor,
    reconstructed: torch.Tensor,
) -> dict:
    """Check the walked-through result against the engine's quantizer.

    The derivation calls the engine's scale functions, so this should agree
    exactly. Asserting it is what makes "reuses the engine" a fact rather
    than a claim.
    """

    quantizer = QuantizerRegistry.get(spec.precision)

    engine_result = quantizer.dequantize(quantizer.quantize(weights))

    engine_flat = engine_result.detach().float().reshape(-1)

    return {
        "checked_against": (
            f"engine QuantizerRegistry.get({spec.precision.value}) round trip"
        ),
        "agrees": bool(torch.equal(engine_flat, reconstructed)),
        "max_difference": numbers.number(
            (engine_flat - reconstructed).abs().max()
        ).as_dict(),
    }


# ---------------------------------------------------------------------------
# Per-element table
# ---------------------------------------------------------------------------

def quantize_table(precision, weights: torch.Tensor) -> dict:
    """Every weight, its code, its reconstruction and its error.

    The table the frontend renders beside the derivation. Bounded by
    MAX_DETAIL_ELEMENTS, because the response is the cost.
    """

    spec = integer_format(precision)

    limits.validate_detail_request(weights.numel())

    quantizer = QuantizerRegistry.get(spec.precision)

    quantized = quantizer.quantize(weights)

    reconstructed = quantizer.dequantize(quantized)

    flat = weights.detach().float().reshape(-1)
    back = reconstructed.detach().float().reshape(-1)

    codes = _codes_of(spec, quantized)

    rows = []

    for index in range(flat.numel()):

        original = flat[index].item()
        decoded = back[index].item()
        code = int(codes[index]) if codes is not None else None

        rows.append(
            {
                "index": index,
                "original": numbers.number(original).as_dict(),
                "code": code,
                "code_bits": (
                    format(code & ((1 << spec.bits) - 1), f"0{spec.bits}b")
                    if code is not None
                    else None
                ),
                "reconstructed": numbers.number(decoded).as_dict(),
                "error": numbers.number(abs(original - decoded)).as_dict(),
                "at_code_limit": (
                    code in (spec.quant_min, spec.quant_max)
                    if code is not None
                    else None
                ),
            }
        )

    scale = quantized.scale
    zero_point = quantized.zero_point

    return {
        "format": spec.as_dict(),
        "scale": numbers.optional(
            scale.reshape(-1)[0].item() if scale is not None else None
        ),
        "zero_point": (
            int(zero_point.reshape(-1)[0].item())
            if zero_point is not None
            else None
        ),
        "rows": rows,
        "payload_bytes": quantized.data_memory_bytes,
        "metadata_bytes": quantized.metadata_memory_bytes,
        "compression_ratio": numbers.number(
            quantized.compression_ratio
        ).as_dict(),
        "clipped_count": sum(
            1 for row in rows if row["at_code_limit"] is True
        ),
        "note": (
            "Codes at a limit are worth watching: they are the weights the "
            "clip reached, so their error is not bounded by half the scale."
        ),
    }


def _codes_of(spec: IntegerFormat, quantized) -> list[int] | None:
    """Recover the integer codes from a payload, unpacking if needed."""

    if not spec.is_packed:
        return [int(value) for value in quantized.data.reshape(-1).tolist()]

    unpacker = (
        unpack_int4 if spec.nibble_packing == "signed" else unpack_uint4
    )

    values = unpacker(quantized.data, quantized.num_parameters)

    return [int(value) for value in values.reshape(-1).tolist()]


# ---------------------------------------------------------------------------
# Symmetric against asymmetric
# ---------------------------------------------------------------------------

def compare_scaling_modes(weights: torch.Tensor, bits: int = 8) -> dict:
    """Quantize one tensor both ways and show which wins, and why.

    The comparison that makes the choice concrete: on centred data the two
    are close and symmetric is cheaper; on offset data asymmetric wins by a
    margin that grows with the offset.
    """

    limits.validate_detail_request(weights.numel())

    if bits not in (4, 8):
        raise ValueError(
            "This comparison runs at 4 or 8 bits, where both a symmetric and "
            "an asymmetric engine format exist"
        )

    symmetric = PrecisionType.INT8 if bits == 8 else PrecisionType.INT4
    asymmetric = PrecisionType.UINT8 if bits == 8 else PrecisionType.UINT4

    from custom_lllm_infereence_engine.engine.quantization.analysis import (
        QuantizationAnalyzer,
    )

    results = {}

    for name, precision in (
        ("symmetric", symmetric),
        ("asymmetric", asymmetric),
    ):

        quantizer = QuantizerRegistry.get(precision)

        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        results[name] = {
            "precision": precision.value,
            "error": _error_summary(report.error),
            "metadata_bytes": report.memory.total_metadata_memory_bytes,
            "effective_bits_per_weight": numbers.number(
                report.memory.effective_bits_per_weight
            ).as_dict(),
        }

    flat = weights.detach().float().reshape(-1)

    midpoint = ((flat.max() + flat.min()) / 2).item()

    symmetric_error = results["symmetric"]["error"]["relative_l2_percentage"][
        "value"
    ]
    asymmetric_error = results["asymmetric"]["error"][
        "relative_l2_percentage"
    ]["value"]

    return {
        "bits": bits,
        "statistics": {
            "minimum": numbers.number(flat.min()).as_dict(),
            "maximum": numbers.number(flat.max()).as_dict(),
            "midpoint": numbers.number(midpoint).as_dict(),
            "is_centred": abs(midpoint) < 0.1 * flat.abs().max().item(),
        },
        "results": results,
        "winner": (
            "asymmetric"
            if asymmetric_error < symmetric_error
            else "symmetric"
        ),
        "explanation": _mode_comparison_note(
            midpoint, flat, symmetric_error, asymmetric_error
        ),
    }


def _mode_comparison_note(midpoint, flat, symmetric_error, asymmetric_error):

    offset_fraction = (
        abs(midpoint) / flat.abs().max().item()
        if flat.abs().max().item() > 0
        else 0.0
    )

    if offset_fraction < 0.1:
        return (
            f"The data is roughly centred — its midpoint is "
            f"{offset_fraction:.1%} of its largest magnitude — so both modes "
            f"use most of their range and the errors are close "
            f"({symmetric_error:.3f}% against {asymmetric_error:.3f}%). The "
            f"symmetric format is the better choice here because it needs no "
            f"zero point, so it carries less metadata for the same accuracy."
        )

    return (
        f"The data is offset: its midpoint is {offset_fraction:.1%} of its "
        f"largest magnitude. A symmetric scale must cover from -max to +max "
        f"and spends codes on a region containing no weights, which is why "
        f"its error is {symmetric_error:.3f}% against the asymmetric "
        f"{asymmetric_error:.3f}%. The asymmetric format pays one extra "
        f"number per group for the zero point and earns it back."
    )


def _error_summary(error) -> dict:

    return {
        "mean_absolute_error": numbers.number(
            error.mean_absolute_error
        ).as_dict(),
        "max_absolute_error": numbers.number(
            error.max_absolute_error
        ).as_dict(),
        "root_mean_squared_error": numbers.number(
            error.root_mean_squared_error
        ).as_dict(),
        "relative_l2_percentage": numbers.number(
            error.relative_l2_error_percentage
        ).as_dict(),
        "cosine_similarity": numbers.optional(error.cosine_similarity),
    }
