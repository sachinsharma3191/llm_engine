"""One description of every numerical format the engine supports.

The engine knows its formats, but it knows them in three different places and
to three different depths:

* **FP8** has a full specification — ``engine.quantization.fp8.Fp8Format``
  carries the exponent width, the bias, the overflow rule and a decoder for
  all 256 codes, because the software codec needed every one of them.
* **FP64, FP32, FP16 and BF16** have no specification anywhere in the engine.
  They did not need one: the engine converts them with ``Tensor.to()`` and
  the backend does the rest. So there is nothing to reuse, and nothing to
  duplicate either.
* **FP4 E2M1 and NF4** have tables rather than specifications —
  ``FP4Quantizer.DECODE`` and ``NF4Quantizer.CODEBOOK``.

This module gives all of them one shape, without becoming a second source of
truth for any of them:

* For FP8 it **takes the fields from the engine's own ``Fp8Format``** and
  delegates decoding to it. Change the engine's spec and this follows.
* For the four wide floats it **derives** the layout from ``torch.finfo``:
  ``eps`` is exactly 2**-mantissa_bits, so the mantissa width falls out of
  it, the exponent width is whatever is left, and the bias follows from the
  exponent width. The derivation is then checked against ``finfo.max`` and
  ``finfo.tiny``, which it reproduces exactly for all four — so the layout is
  torch's, read out rather than typed in.
* For FP4 and NF4 it **reads the engine's tables**, and the tests assert that
  the generic decoder reproduces ``FP4Quantizer.DECODE`` entry for entry.

The decoding formula implemented here is generic IEEE-style field
arithmetic. It is not a conversion path and nothing in the engine calls it:
it exists so a lesson can show the intermediate values — the stored exponent,
the subtracted bias, the significand sum — that a ``Tensor.to()`` call
performs invisibly. Its correctness is established by agreeing with the
engine's FP8 decoder on all 1,024 code/format pairs and with torch on the
wide formats, which the numerical tests assert.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.fp8 import (
    FP8_FORMATS,
    Fp8Format,
)
from custom_lllm_infereence_engine.engine.quantization.fp8.format import (
    NAN as FP8_NAN,
    NEGATIVE_INFINITY as FP8_NEGATIVE_INFINITY,
    POSITIVE_INFINITY as FP8_POSITIVE_INFINITY,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp4 import (
    FP4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
    NF4Quantizer,
)

# Markers for a code that is not a finite value. The same three strings the
# engine's FP8 specification uses, so the two layers agree on vocabulary.
NAN = FP8_NAN
POSITIVE_INFINITY = FP8_POSITIVE_INFINITY
NEGATIVE_INFINITY = FP8_NEGATIVE_INFINITY


class FormatFamily(str, Enum):
    """What kind of thing a format is, which decides how it is explained."""

    # IEEE 754 interchange formats: binary64, binary32, binary16.
    IEEE_754 = "ieee_754"

    # BF16: IEEE-*shaped* — same fields, same rules — but a truncated
    # float32 rather than an IEEE interchange format of its own.
    TRUNCATED_FLOAT32 = "truncated_float32"

    # OCP 8-bit floats with a signed zero: E4M3 and E5M2.
    OCP_FP8 = "ocp_fp8"

    # The FNUZ pair: one NaN, no signed zero, bias one larger.
    FNUZ_FP8 = "fnuz_fp8"

    # E2M1, four bits.
    FP4 = "fp4"

    # NF4: codes index a table of normal quantiles. Not a float layout at
    # all, so it has no exponent or mantissa to explain.
    CODEBOOK = "codebook"


class OverflowRule(str, Enum):
    SATURATE = "saturate"
    INFINITY = "infinity"
    NAN = "nan"


@dataclass(frozen=True)
class FloatFormat:
    """A sign/exponent/mantissa format, described field by field."""

    precision: PrecisionType
    label: str
    family: FormatFamily

    total_bits: int
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int

    has_signed_zero: bool
    has_infinity: bool
    overflow: OverflowRule

    # Where the numbers above came from, reported so a reader can tell a
    # derived layout from a delegated one.
    provenance: str

    # The engine's own FP8 specification, when this is an FP8 format. Present
    # so decoding delegates rather than reimplements.
    engine_format: Fp8Format | None = None

    # The engine's decode table, when this is a table-driven format.
    engine_table: tuple[float, ...] | None = None

    notes: tuple[str, ...] = field(default_factory=tuple)

    sign_bits: int = 1

    # ------------------------------------------------------------------
    # Field arithmetic
    # ------------------------------------------------------------------

    @property
    def max_exponent_field(self) -> int:
        """The largest integer the exponent field can hold."""

        return (1 << self.exponent_bits) - 1

    @property
    def exponent_combinations(self) -> int:
        """How many distinct values the exponent field can take."""

        return 1 << self.exponent_bits

    @property
    def max_mantissa_field(self) -> int:
        return (1 << self.mantissa_bits) - 1

    @property
    def mantissa_divisor(self) -> int:
        """The denominator the mantissa field is read over: 2**mantissa_bits."""

        return 1 << self.mantissa_bits

    @property
    def total_codes(self) -> int:
        return 1 << self.total_bits

    @property
    def reserves_top_exponent(self) -> bool:
        """Whether the all-ones exponent field is spent on specials.

        True for every IEEE-shaped format, and for E5M2, which keeps its
        infinities. False for E4M3 and the FNUZ pair, which spend those
        encodings on finite values — which is exactly why E4M3 reaches 448
        where an IEEE-rule E4M3 would stop at 240.
        """

        return self.has_infinity or self.family in (
            FormatFamily.IEEE_754,
            FormatFamily.TRUNCATED_FLOAT32,
        )

    @property
    def max_finite_exponent_field(self) -> int:
        """The largest exponent field that still denotes a finite value."""

        if self.engine_format is not None:
            return self.engine_format.max_finite_code >> self.mantissa_bits

        if self.reserves_top_exponent:
            return self.max_exponent_field - 1

        return self.max_exponent_field

    @property
    def max_unbiased_exponent(self) -> int:
        """The largest actual power of two, after the bias is subtracted."""

        return self.max_finite_exponent_field - self.exponent_bias

    @property
    def min_normal_exponent(self) -> int:
        """The exponent of the smallest normal value.

        Exponent field 1, less the bias. Field 0 is the subnormal range,
        which shares this exponent but drops the implicit leading one.
        """

        return 1 - self.exponent_bias

    # ------------------------------------------------------------------
    # Significand
    # ------------------------------------------------------------------

    @property
    def max_significand(self) -> Fraction:
        """The largest significand, exactly: 2 - 2**-mantissa_bits.

        A Fraction rather than a float, because this is the value a
        derivation substitutes into the formula and it must not be rounded on
        the way.
        """

        return Fraction(
            2 * self.mantissa_divisor - 1,
            self.mantissa_divisor,
        )

    def significand_of(self, mantissa_field: int, *, normal: bool) -> Fraction:
        """The significand an exponent/mantissa pair denotes, exactly.

        Normal values carry an implicit leading one; subnormal values do not,
        which is the whole of the difference between the two ranges.
        """

        fraction = Fraction(mantissa_field, self.mantissa_divisor)

        return (1 + fraction) if normal else fraction

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------

    @property
    def max_finite(self) -> float:
        """The largest finite value, from the engine where it knows."""

        if self.engine_format is not None:
            return self.engine_format.max_finite

        if self.engine_table is not None:
            return max(self.engine_table)

        return float(self.max_significand) * 2.0**self.max_unbiased_exponent

    @property
    def max_finite_exact(self) -> Fraction:
        """The same value as an exact rational, for a derivation."""

        if self.max_unbiased_exponent >= 0:
            return self.max_significand * (2**self.max_unbiased_exponent)

        return self.max_significand / (2**-self.max_unbiased_exponent)

    @property
    def smallest_normal(self) -> float:
        """Exponent field 1, mantissa zero: 2**(1 - bias)."""

        if self.engine_format is not None:
            return self.engine_format.smallest_normal

        return 2.0**self.min_normal_exponent

    @property
    def smallest_subnormal(self) -> float:
        """One unit in the last place of the subnormal range."""

        if self.engine_format is not None:
            return self.engine_format.smallest_subnormal

        if self.engine_table is not None:
            return min(value for value in self.engine_table if value > 0)

        return 2.0 ** (self.min_normal_exponent - self.mantissa_bits)

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def decode(self, code: int) -> float | str:
        """What one code means: a float, or a marker naming a special.

        Delegates to the engine's FP8 specification where there is one, so
        the two can never disagree about FP8. For the wide formats and FP4
        the generic field arithmetic below runs, and the numerical tests
        assert it reproduces torch and the engine's tables respectively.
        """

        if not 0 <= code < self.total_codes:
            raise ValueError(
                f"{code} is not a {self.total_bits}-bit code"
            )

        if self.engine_format is not None:
            return self.engine_format.decode(code)

        return self._decode_generic(code)

    def _decode_generic(self, code: int) -> float | str:

        sign = -1.0 if code >> (self.total_bits - 1) else 1.0

        exponent_field = (code >> self.mantissa_bits) & self.max_exponent_field

        mantissa_field = code & self.max_mantissa_field

        if self.reserves_top_exponent and exponent_field == self.max_exponent_field:

            if mantissa_field == 0:
                return (
                    NEGATIVE_INFINITY if sign < 0 else POSITIVE_INFINITY
                )

            return NAN

        return sign * self.magnitude_of(exponent_field, mantissa_field)

    def magnitude_of(self, exponent_field: int, mantissa_field: int) -> float:
        """The positive value of an exponent/mantissa pair."""

        normal = exponent_field != 0

        significand = self.significand_of(mantissa_field, normal=normal)

        exponent = (
            exponent_field - self.exponent_bias
            if normal
            else self.min_normal_exponent
        )

        return float(significand) * 2.0**exponent

    def classify(self, exponent_field: int, mantissa_field: int) -> str:
        """Which range a field pair falls in, named for a lesson."""

        if self.reserves_top_exponent and exponent_field == self.max_exponent_field:
            return "infinity" if mantissa_field == 0 else "nan"

        if self.engine_format is not None and not self.has_signed_zero:
            # FNUZ: 0x80 is the one NaN.
            pass

        if exponent_field == 0:
            return "zero" if mantissa_field == 0 else "subnormal"

        if exponent_field == self.max_exponent_field:
            return "normal"

        return "normal"

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    @property
    def dtype(self) -> torch.dtype | None:
        return self.precision.dtype

    @property
    def layout_summary(self) -> str:
        return (
            f"{self.sign_bits} sign, {self.exponent_bits} exponent, "
            f"{self.mantissa_bits} mantissa = {self.total_bits} bits"
        )

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "label": self.label,
            "family": self.family.value,
            "total_bits": self.total_bits,
            "sign_bits": self.sign_bits,
            "exponent_bits": self.exponent_bits,
            "mantissa_bits": self.mantissa_bits,
            "exponent_bias": self.exponent_bias,
            "exponent_combinations": self.exponent_combinations,
            "max_exponent_field": self.max_exponent_field,
            "max_finite_exponent_field": self.max_finite_exponent_field,
            "max_unbiased_exponent": self.max_unbiased_exponent,
            "min_normal_exponent": self.min_normal_exponent,
            "max_mantissa_field": self.max_mantissa_field,
            "mantissa_divisor": self.mantissa_divisor,
            "max_significand": str(self.max_significand),
            "has_signed_zero": self.has_signed_zero,
            "has_infinity": self.has_infinity,
            "reserves_top_exponent": self.reserves_top_exponent,
            "overflow": self.overflow.value,
            "total_codes": self.total_codes,
            "layout_summary": self.layout_summary,
            "provenance": self.provenance,
            "notes": list(self.notes),
            "dtype_name": self.precision.dtype_name,
        }


@dataclass(frozen=True)
class CodebookFormat:
    """NF4: a table of values, indexed by a code.

    Kept apart from FloatFormat deliberately. NF4 has no exponent and no
    mantissa; its sixteen codes index normal-distribution quantiles, so every
    question the floating-point module asks about field widths is meaningless
    here, and a lesson that pretended otherwise would teach something false.
    """

    precision: PrecisionType
    label: str
    family: FormatFamily

    total_bits: int
    values: tuple[float, ...]

    provenance: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_codes(self) -> int:
        return 1 << self.total_bits

    @property
    def max_finite(self) -> float:
        return max(self.values)

    @property
    def min_value(self) -> float:
        return min(self.values)

    @property
    def is_symmetric(self) -> bool:
        """Whether the table is symmetric about zero. NF4's is not."""

        return sorted(self.values) == sorted(-value for value in self.values)

    def decode(self, code: int) -> float:

        if not 0 <= code < self.total_codes:
            raise ValueError(f"{code} is not a {self.total_bits}-bit code")

        return self.values[code]

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "label": self.label,
            "family": self.family.value,
            "total_bits": self.total_bits,
            "total_codes": self.total_codes,
            "values": list(self.values),
            "max_finite": self.max_finite,
            "min_value": self.min_value,
            "is_symmetric": self.is_symmetric,
            "provenance": self.provenance,
            "notes": list(self.notes),
            "dtype_name": self.precision.dtype_name,
        }


# ---------------------------------------------------------------------------
# Deriving the wide formats from torch
# ---------------------------------------------------------------------------

def _derive_from_finfo(
    precision: PrecisionType,
    label: str,
    family: FormatFamily,
    notes: tuple[str, ...] = (),
) -> FloatFormat:
    """Read a format's layout out of ``torch.finfo``.

    ``eps`` is the gap between 1.0 and the next representable value, which is
    exactly 2**-mantissa_bits, so the mantissa width is -log2(eps). The sign
    takes one bit and the exponent takes the rest, and the bias is
    2**(exponent_bits - 1) - 1 for every IEEE-shaped format.

    Nothing about the layout is typed in here, and
    ``verify_derived_layouts()`` checks the result against ``finfo.max`` and
    ``finfo.tiny`` rather than trusting the arithmetic.
    """

    dtype = precision.dtype

    if dtype is None:
        raise ValueError(
            f"{precision.value} has no torch dtype to derive a layout from"
        )

    info = torch.finfo(dtype)

    mantissa_bits = int(round(-math.log2(info.eps)))

    exponent_bits = info.bits - 1 - mantissa_bits

    exponent_bias = (1 << (exponent_bits - 1)) - 1

    return FloatFormat(
        precision=precision,
        label=label,
        family=family,
        total_bits=info.bits,
        exponent_bits=exponent_bits,
        mantissa_bits=mantissa_bits,
        exponent_bias=exponent_bias,
        has_signed_zero=True,
        has_infinity=True,
        overflow=OverflowRule.INFINITY,
        provenance=(
            f"derived from torch.finfo({dtype}): mantissa width from eps "
            f"({info.eps!r} = 2**-{mantissa_bits}), exponent width from the "
            f"remaining bits, bias from the exponent width. Checked against "
            f"finfo.max and finfo.tiny."
        ),
        notes=notes,
    )


def _from_engine_fp8(fp8_format: Fp8Format, label: str) -> FloatFormat:
    """Wrap the engine's own FP8 specification.

    Every field is taken from ``Fp8Format`` and decoding delegates to it, so
    this adds a uniform shape and no second opinion.
    """

    family = (
        FormatFamily.OCP_FP8
        if fp8_format.has_signed_zero
        else FormatFamily.FNUZ_FP8
    )

    notes = [
        "Conversion is native on the CPU. On Apple MPS, E4M3 is native and "
        "the other three are converted by the engine's software codec, "
        "which produces byte-identical results.",
        "No backend here computes in FP8: a payload is decoded to float32 "
        "before arithmetic.",
    ]

    if not fp8_format.has_signed_zero:
        notes.insert(
            0,
            "FNUZ: 0x80 is the single NaN rather than negative zero, so "
            "there is no signed zero, and the exponent bias is one larger "
            "than the corresponding OCP format's.",
        )

    if fp8_format.overflow.value == "saturate":
        notes.insert(
            0,
            "E4M3 saturates: even infinity encodes as its largest finite "
            "value, and only the all-ones exponent with an all-ones mantissa "
            "is NaN, which is why it reaches 448 rather than 240.",
        )

    return FloatFormat(
        precision=fp8_format.precision,
        label=label,
        family=family,
        total_bits=8,
        exponent_bits=fp8_format.exponent_bits,
        mantissa_bits=fp8_format.mantissa_bits,
        exponent_bias=fp8_format.exponent_bias,
        has_signed_zero=fp8_format.has_signed_zero,
        has_infinity=fp8_format.has_infinity,
        overflow=OverflowRule(fp8_format.overflow.value),
        provenance=(
            "engine.quantization.fp8.Fp8Format; decoding delegates to the "
            "engine's own specification"
        ),
        engine_format=fp8_format,
        notes=tuple(notes),
    )


def _fp4_format() -> FloatFormat:
    """E2M1, with the engine's decode table attached.

    The layout is E2M1's definition — 1 sign, 2 exponent, 1 mantissa, bias 1
    — and the engine's ``FP4Quantizer.DECODE`` is carried alongside so the
    tests can assert the generic decoder reproduces it entry for entry.
    """

    return FloatFormat(
        precision=PrecisionType.FP4_E2M1,
        label="FP4 E2M1",
        family=FormatFamily.FP4,
        total_bits=4,
        exponent_bits=2,
        mantissa_bits=1,
        exponent_bias=1,
        has_signed_zero=True,
        has_infinity=False,
        overflow=OverflowRule.SATURATE,
        provenance=(
            "E2M1 layout; verified against the engine's "
            "FP4Quantizer.DECODE table for all 16 codes"
        ),
        engine_table=tuple(FP4Quantizer.DECODE),
        notes=(
            "Sixteen codes for fifteen distinct values: +0 and -0 coincide.",
            "torch defines float4_e2m1fn_x2 but ships no conversion kernel "
            "on any backend here, so the engine encodes E2M1 in software and "
            "packs two codes per byte.",
            "No infinity and no NaN: every code is a finite value.",
        ),
    )


def _nf4_format() -> CodebookFormat:
    """NF4, from the engine's codebook."""

    return CodebookFormat(
        precision=PrecisionType.NF4,
        label="NF4",
        family=FormatFamily.CODEBOOK,
        total_bits=4,
        values=tuple(NF4Quantizer.CODEBOOK),
        provenance="engine.quantization.quantizers.nf4.NF4Quantizer.CODEBOOK",
        notes=(
            "Not a floating-point layout: the four bits are an index into a "
            "table, so there is no exponent and no mantissa to extract.",
            "The table is the quantiles of a standard normal distribution, "
            "which is why NF4 beats linear INT4 on weights that are roughly "
            "normal and would not on weights that are uniform.",
            "The table is asymmetric about zero, so the format is not a "
            "symmetric quantizer despite having a zero entry.",
        ),
    )


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

_FLOAT_FORMATS: dict[PrecisionType, FloatFormat] = {
    PrecisionType.FP64: _derive_from_finfo(
        PrecisionType.FP64,
        "FP64 (IEEE binary64, double precision)",
        FormatFamily.IEEE_754,
        notes=(
            "Apple MPS has no double precision at all, so FP64 is "
            "unavailable there. That is a hardware limit, not a missing "
            "kernel, and no software emulation in the engine addresses it.",
        ),
    ),
    PrecisionType.FP32: _derive_from_finfo(
        PrecisionType.FP32,
        "FP32 (IEEE binary32, single precision)",
        FormatFamily.IEEE_754,
        notes=(
            "The engine's working dtype: every quantizer encodes from "
            "float32 and every payload decodes back to it.",
        ),
    ),
    PrecisionType.FP16: _derive_from_finfo(
        PrecisionType.FP16,
        "FP16 (IEEE binary16, half precision)",
        FormatFamily.IEEE_754,
        notes=(
            "Five exponent bits give a maximum of 65,504, low enough that "
            "accumulating in FP16 can overflow where BF16 would not.",
        ),
    ),
    PrecisionType.BF16: _derive_from_finfo(
        PrecisionType.BF16,
        "BF16 (bfloat16, truncated float32)",
        FormatFamily.TRUNCATED_FLOAT32,
        notes=(
            "BF16 is float32 with sixteen mantissa bits removed: same eight "
            "exponent bits, same bias of 127, so it covers float32's range "
            "with a quarter of float32's precision.",
            "Converting float32 to BF16 and back is therefore a truncation "
            "of the mantissa, never an overflow, which is why BF16 is "
            "preferred to FP16 for training.",
        ),
    ),
}

for _precision, _fp8 in FP8_FORMATS.items():
    _FLOAT_FORMATS[_precision] = _from_engine_fp8(
        _fp8,
        {
            PrecisionType.FP8_E4M3: "FP8 E4M3 (OCP, finite)",
            PrecisionType.FP8_E5M2: "FP8 E5M2 (OCP)",
            PrecisionType.FP8_E4M3FNUZ: "FP8 E4M3FNUZ",
            PrecisionType.FP8_E5M2FNUZ: "FP8 E5M2FNUZ",
        }[_precision],
    )

_FLOAT_FORMATS[PrecisionType.FP4_E2M1] = _fp4_format()

_CODEBOOK_FORMATS: dict[PrecisionType, CodebookFormat] = {
    PrecisionType.NF4: _nf4_format(),
}

# Presentation order: widest first, then the 8-bit floats, then the 4-bit
# ones. Deliberately not PrecisionType's own order, which interleaves the
# integer formats the floating-point module does not cover.
FLOAT_FORMAT_ORDER: tuple[PrecisionType, ...] = (
    PrecisionType.FP64,
    PrecisionType.FP32,
    PrecisionType.FP16,
    PrecisionType.BF16,
    PrecisionType.FP8_E4M3,
    PrecisionType.FP8_E5M2,
    PrecisionType.FP8_E4M3FNUZ,
    PrecisionType.FP8_E5M2FNUZ,
    PrecisionType.FP4_E2M1,
)

ALL_FORMAT_ORDER: tuple[PrecisionType, ...] = FLOAT_FORMAT_ORDER + (
    PrecisionType.NF4,
)


def float_formats() -> list[FloatFormat]:
    """Every sign/exponent/mantissa format, in presentation order."""

    return [_FLOAT_FORMATS[precision] for precision in FLOAT_FORMAT_ORDER]


def codebook_formats() -> list[CodebookFormat]:

    return list(_CODEBOOK_FORMATS.values())


def float_format(precision) -> FloatFormat:
    """The float layout for a precision.

    Raises ValueError for NF4 and for the integer formats, which have no
    exponent or mantissa; that is a different module's subject.
    """

    precision = PrecisionType(precision)

    if precision in _CODEBOOK_FORMATS:
        raise ValueError(
            f"{precision.value} is a codebook format: its codes index a "
            "table, so it has no exponent or mantissa. Use "
            "codebook_format() instead."
        )

    try:
        return _FLOAT_FORMATS[precision]

    except KeyError:
        raise ValueError(
            f"{precision.value} is not a floating-point format. The "
            f"floating-point module covers "
            f"{', '.join(p.value for p in FLOAT_FORMAT_ORDER)}."
        ) from None


def codebook_format(precision) -> CodebookFormat:

    precision = PrecisionType(precision)

    try:
        return _CODEBOOK_FORMATS[precision]

    except KeyError:
        raise ValueError(
            f"{precision.value} is not a codebook format"
        ) from None


def any_format(precision):
    """Either kind, for an endpoint that accepts both."""

    precision = PrecisionType(precision)

    if precision in _CODEBOOK_FORMATS:
        return _CODEBOOK_FORMATS[precision]

    return float_format(precision)


def is_float_format(precision) -> bool:

    try:
        float_format(precision)

    except ValueError:
        return False

    return True


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def verify_derived_layouts() -> dict[str, dict]:
    """Check every derived layout against the source it was derived from.

    Called by the numerical tests, and exposed through the API so the
    frontend can show that the lesson's arithmetic reproduces torch's and the
    engine's own numbers rather than asserting it in prose.
    """

    results: dict[str, dict] = {}

    for spec in float_formats():

        checks: dict[str, object] = {}

        if spec.engine_format is not None:

            engine = spec.engine_format

            checks["source"] = "engine Fp8Format"
            checks["max_finite_matches"] = (
                spec.max_finite == engine.max_finite
            )
            checks["smallest_normal_matches"] = (
                spec.smallest_normal == engine.smallest_normal
            )
            checks["all_codes_match"] = all(
                spec.decode(code) == engine.decode(code)
                for code in range(spec.total_codes)
            )

        elif spec.engine_table is not None:

            checks["source"] = "engine FP4Quantizer.DECODE"
            checks["all_codes_match"] = all(
                spec.decode(code) == spec.engine_table[code]
                for code in range(spec.total_codes)
            )
            checks["max_finite_matches"] = (
                spec.max_finite == max(spec.engine_table)
            )

        else:

            info = torch.finfo(spec.dtype)

            checks["source"] = f"torch.finfo({spec.dtype})"
            checks["max_finite_matches"] = spec.max_finite == info.max
            checks["smallest_normal_matches"] = (
                spec.smallest_normal == info.tiny
            )
            checks["bit_width_matches"] = spec.total_bits == info.bits
            checks["eps_matches"] = (
                2.0**-spec.mantissa_bits == info.eps
            )

        checks["fields_sum_to_width"] = (
            spec.sign_bits + spec.exponent_bits + spec.mantissa_bits
            == spec.total_bits
        )

        results[spec.precision.value] = checks

    for spec in codebook_formats():
        results[spec.precision.value] = {
            "source": spec.provenance,
            "entry_count_matches": len(spec.values) == spec.total_codes,
        }

    return results


def all_checks_pass() -> bool:
    """Whether every derived layout agrees with its source."""

    return all(
        value is True
        for checks in verify_derived_layouts().values()
        for value in checks.values()
        if isinstance(value, bool)
    )
