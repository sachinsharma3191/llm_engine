"""What an FP8 format *is*, independent of any backend that implements it.

This module is pure arithmetic over a bit layout. It never touches
``torch.float8_*``, so it describes a format correctly on a backend that has
no FP8 kernels at all — which is the whole point: the software codec derives
its tables from here, so it cannot inherit a gap in the backend it is meant
to work around.

The four formats
----------------
Two are IEEE-754-shaped binary8 types (OCP FP8):

* **E4M3** (``float8_e4m3fn``) — 1 sign, 4 exponent, 3 mantissa, bias 7.
  "fn" is "finite": it spends the would-be infinity encodings on finite
  values instead, keeping only ``S.1111.111`` for NaN, so its largest finite
  value is 448 rather than 240.
* **E5M2** (``float8_e5m2``) — 1 sign, 5 exponent, 2 mantissa, bias 15. The
  one variant that keeps infinities, so it has 2 infinity and 6 NaN codes and
  a maximum finite value of 57344.

Two are the FNUZ variants, which differ in three ways at once, all implied by
the name "finite, NaN, unsigned zero":

* ``0x80`` — what the others use for negative zero — is the *only* NaN.
* There is therefore no negative zero: every magnitude that rounds to zero
  encodes as ``0x00``, whatever its sign.
* The exponent bias is one larger (8 and 16 rather than 7 and 15), which
  shifts the whole value range down by a factor of two: E4M3FNUZ tops out at
  240, not 448.

Overflow is where the four genuinely disagree, and each behaviour below was
measured against this PyTorch build's CPU conversion rather than assumed:

* E4M3 **saturates** — even ``inf`` encodes as 448.
* E5M2 goes to **infinity** once the value reaches the round-to-nearest
  boundary at 61440.
* both FNUZ variants go to **NaN** at their own boundary (248 and 61440),
  because they have no infinity to go to.

Rounding is round-to-nearest-even throughout, including at the overflow
boundary, which is why that boundary lands exactly on the midpoint.
"""

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType


class OverflowBehaviour(str, Enum):
    """What a format does with a magnitude above its largest finite value."""

    # Clamp to the largest finite value, unconditionally. E4M3's choice.
    SATURATE = "saturate"

    # Round to infinity, which only a format that has one can do.
    INFINITY = "infinity"

    # Round to NaN, the FNUZ variants' choice.
    NAN = "nan"


# A value, or the fact that this encoding is not one.
NAN = "nan"
POSITIVE_INFINITY = "+inf"
NEGATIVE_INFINITY = "-inf"


@dataclass(frozen=True)
class Fp8Format:
    """One 8-bit float format, described by its bit layout.

    Everything a codec needs is derived from these six fields; nothing here
    is tabulated by hand, so a transcription slip cannot hide in a table of
    256 numbers.
    """

    precision: PrecisionType

    # The torch dtype name, for the native backend and for capability probes.
    dtype_name: str

    exponent_bits: int
    mantissa_bits: int

    # Subtracted from the stored exponent field. One larger for FNUZ.
    exponent_bias: int

    # False for the FNUZ variants, which also implies NaN lives at 0x80.
    has_signed_zero: bool

    has_infinity: bool

    overflow: OverflowBehaviour

    TOTAL_CODES: ClassVar[int] = 256
    SIGN_BIT: ClassVar[int] = 0x80

    # ------------------------------------------------------------------
    # Field arithmetic
    # ------------------------------------------------------------------

    def __post_init__(self):

        if self.exponent_bits + self.mantissa_bits != 7:
            raise ValueError(
                f"{self.precision.value}: {self.exponent_bits} exponent + "
                f"{self.mantissa_bits} mantissa bits leaves no room for the "
                "sign bit in 8"
            )

        if self.has_infinity and self.overflow is not OverflowBehaviour.INFINITY:
            raise ValueError(
                f"{self.precision.value} has infinities but does not round "
                "overflow to them"
            )

        if not self.has_signed_zero and self.has_infinity:
            raise ValueError(
                f"{self.precision.value}: an FNUZ format spends the infinity "
                "encodings on finite values"
            )

    @property
    def max_exponent_field(self) -> int:
        return (1 << self.exponent_bits) - 1

    @property
    def max_mantissa_field(self) -> int:
        return (1 << self.mantissa_bits) - 1

    @property
    def mantissa_divisor(self) -> int:
        return 1 << self.mantissa_bits

    @property
    def nan_code(self) -> int:
        """The code a NaN input encodes to, before any sign is applied."""

        if not self.has_signed_zero:
            # FNUZ: the one NaN encoding, and it is already sign-set.
            return self.SIGN_BIT

        return 0x7F

    @property
    def nan_is_signed(self) -> bool:
        """Whether the sign of a NaN input survives encoding.

        It does for the IEEE-shaped formats, whose NaN is an exponent/mantissa
        pattern that leaves the sign bit free; FNUZ has exactly one NaN code,
        so the sign is dropped.
        """

        return self.has_signed_zero

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------

    def magnitude_of(self, exponent_field: int, mantissa_field: int) -> float:
        """The positive value of an exponent/mantissa pair.

        Subnormal when the exponent field is zero: no implicit leading one,
        and the exponent is pinned at the smallest normal one.
        """

        if exponent_field == 0:
            return (mantissa_field / self.mantissa_divisor) * 2.0 ** (
                1 - self.exponent_bias
            )

        return (1.0 + mantissa_field / self.mantissa_divisor) * 2.0 ** (
            exponent_field - self.exponent_bias
        )

    def decode(self, code: int) -> float | str:
        """One code's meaning: a float, or NAN / POSITIVE_INFINITY / ... .

        Specials are returned as the marker strings rather than as float
        values so a caller can tell ``-0.0`` from a sign-carrying NaN without
        inspecting bits.
        """

        if not 0 <= code < self.TOTAL_CODES:
            raise ValueError(f"{code} is not an 8-bit code")

        sign = -1.0 if code & self.SIGN_BIT else 1.0

        exponent_field = (code >> self.mantissa_bits) & self.max_exponent_field

        mantissa_field = code & self.max_mantissa_field

        if not self.has_signed_zero:

            if code == self.SIGN_BIT:
                return NAN

            return sign * self.magnitude_of(exponent_field, mantissa_field)

        if exponent_field == self.max_exponent_field:

            if self.has_infinity:

                if mantissa_field == 0:
                    return (
                        NEGATIVE_INFINITY if sign < 0 else POSITIVE_INFINITY
                    )

                return NAN

            # E4M3: only the all-ones mantissa is spent on NaN.
            if mantissa_field == self.max_mantissa_field:
                return NAN

        return sign * self.magnitude_of(exponent_field, mantissa_field)

    def decode_table(self) -> list[float | str]:
        """All 256 codes decoded, in code order."""

        return [self.decode(code) for code in range(self.TOTAL_CODES)]

    # ------------------------------------------------------------------
    # Encoding tables
    # ------------------------------------------------------------------

    @property
    def max_finite_code(self) -> int:
        """The largest positive code that is a finite value.

        Positive magnitudes increase monotonically with the code, so this is
        also the index of the largest finite magnitude.
        """

        if not self.has_signed_zero:
            return self.SIGN_BIT - 1

        if self.has_infinity:
            # ...1110 is the last finite exponent; the all-ones field is
            # infinity and NaN.
            return (
                (self.max_exponent_field - 1) << self.mantissa_bits
            ) | self.max_mantissa_field

        # E4M3: the all-ones exponent is finite except for its top mantissa.
        return (
            self.max_exponent_field << self.mantissa_bits
        ) | (self.max_mantissa_field - 1)

    @property
    def max_finite(self) -> float:

        value = self.decode(self.max_finite_code)

        assert isinstance(value, float)

        return value

    @property
    def smallest_subnormal(self) -> float:
        return self.magnitude_of(0, 1)

    @property
    def smallest_normal(self) -> float:
        return self.magnitude_of(1, 0)

    @property
    def overflow_threshold(self) -> float:
        """The magnitude at which a value stops being finite.

        The value one step past the top of the range does not exist, but its
        *midpoint* with the largest finite value is exactly where
        round-to-nearest-even stops producing that largest value. Reporting
        it as a magnitude rather than a code keeps it meaningful for the
        saturating format too, where nothing is rounded past it.
        """

        return (self.max_finite + self.first_unrepresentable) / 2

    @property
    def first_unrepresentable(self) -> float:
        """The value the format would hold next, had it another exponent."""

        top_exponent_field = self.max_finite_code >> self.mantissa_bits

        return 2.0 ** (top_exponent_field + 1 - self.exponent_bias)

    def magnitude_table(self) -> list[float]:
        """Positive magnitudes indexed by code, ascending, plus a sentinel.

        Two properties make the software encoder a single search:

        * For every one of these layouts the positive magnitude rises
          monotonically with the code, so a magnitude's *index* in this list
          **is** its code. No parallel code array is needed, and "round to
          even" is "round to an even index".
        * A non-saturating format gets one extra entry past the end, holding
          the value it would represent next. Rounding to that sentinel is
          overflow, so the boundary needs no special case — it falls out of
          the same nearest-value search, ties included.
        """

        magnitudes = [
            self.decode(code) for code in range(self.max_finite_code + 1)
        ]

        assert all(isinstance(value, float) for value in magnitudes)

        if self.overflow is not OverflowBehaviour.SATURATE:
            magnitudes.append(self.first_unrepresentable)

        return magnitudes

    @property
    def overflow_code(self) -> int:
        """The code the sentinel entry stands for.

        Equal to ``max_finite_code + 1`` for both non-saturating shapes:
        E5M2's infinity directly follows its largest finite value, and FNUZ's
        single NaN at 0x80 directly follows its largest finite value at 0x7F.
        The saturating format has no sentinel and no overflow code.
        """

        if self.overflow is OverflowBehaviour.SATURATE:
            raise ValueError(
                f"{self.precision.value} saturates and has no overflow code"
            )

        return self.max_finite_code + 1

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    @property
    def finite_code_count(self) -> int:
        return sum(
            1 for value in self.decode_table() if isinstance(value, float)
        )

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "dtype_name": self.dtype_name,
            "exponent_bits": self.exponent_bits,
            "mantissa_bits": self.mantissa_bits,
            "exponent_bias": self.exponent_bias,
            "has_signed_zero": self.has_signed_zero,
            "has_infinity": self.has_infinity,
            "overflow": self.overflow.value,
            "max_finite": self.max_finite,
            "smallest_normal": self.smallest_normal,
            "smallest_subnormal": self.smallest_subnormal,
            "overflow_threshold": self.overflow_threshold,
            "finite_codes": self.finite_code_count,
        }


E4M3 = Fp8Format(
    precision=PrecisionType.FP8_E4M3,
    dtype_name="float8_e4m3fn",
    exponent_bits=4,
    mantissa_bits=3,
    exponent_bias=7,
    has_signed_zero=True,
    has_infinity=False,
    overflow=OverflowBehaviour.SATURATE,
)

E5M2 = Fp8Format(
    precision=PrecisionType.FP8_E5M2,
    dtype_name="float8_e5m2",
    exponent_bits=5,
    mantissa_bits=2,
    exponent_bias=15,
    has_signed_zero=True,
    has_infinity=True,
    overflow=OverflowBehaviour.INFINITY,
)

E4M3FNUZ = Fp8Format(
    precision=PrecisionType.FP8_E4M3FNUZ,
    dtype_name="float8_e4m3fnuz",
    exponent_bits=4,
    mantissa_bits=3,
    exponent_bias=8,
    has_signed_zero=False,
    has_infinity=False,
    overflow=OverflowBehaviour.NAN,
)

E5M2FNUZ = Fp8Format(
    precision=PrecisionType.FP8_E5M2FNUZ,
    dtype_name="float8_e5m2fnuz",
    exponent_bits=5,
    mantissa_bits=2,
    exponent_bias=16,
    has_signed_zero=False,
    has_infinity=False,
    overflow=OverflowBehaviour.NAN,
)

FP8_FORMATS: dict[PrecisionType, Fp8Format] = {
    fmt.precision: fmt for fmt in (E4M3, E5M2, E4M3FNUZ, E5M2FNUZ)
}


def format_for(precision: PrecisionType) -> Fp8Format:
    """The specification for an FP8 precision."""

    precision = PrecisionType(precision)

    try:
        return FP8_FORMATS[precision]

    except KeyError:
        raise ValueError(f"{precision.value} is not an FP8 format") from None


def is_fp8(precision) -> bool:
    try:
        return PrecisionType(precision) in FP8_FORMATS

    except ValueError:
        return False
