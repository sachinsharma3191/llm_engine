"""Rendering numbers so JSON can carry them without lying about them.

Three problems this module exists to solve.

**JSON has no NaN or infinity.** ``json.dumps(float("nan"))`` emits the bare
token ``NaN``, which is not valid JSON and which many parsers reject or
silently turn into null. Quantization produces both — FP8 FNUZ overflow is
NaN by design, and relative L2 error is infinity when the original is zero
and the reconstruction is not — so these are real values a lesson must be
able to show. Every float crossing the API is therefore wrapped: finite
values carry a JSON number, and non-finite ones carry ``null`` plus an
explicit ``special`` tag naming what it is.

**A float's decimal form is usually a lie.** ``0.1`` prints as ``0.1`` but is
exactly 0.1000000000000000055511151231257827021181583404541015625. For a
lesson about floating-point representation that difference is the entire
subject, so every number also carries its **exact** decimal expansion, which
is always finite: a binary float is a dyadic rational, and every dyadic
rational terminates in decimal. ``Decimal(float)`` performs no rounding, so
this is the true value rather than a long approximation of it.

**Bit patterns are the lesson.** A float's sign, exponent and mantissa fields
are what the floating-point module teaches, so they are rendered as strings
split on the field boundaries rather than left for the reader to slice.

Nothing here computes anything about quantization. It formats values the
engine produced.
"""

import math
import struct
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import torch

NAN = "nan"
POSITIVE_INFINITY = "+infinity"
NEGATIVE_INFINITY = "-infinity"
NEGATIVE_ZERO = "-0"

# struct format characters for the dtypes that have an IEEE interchange
# encoding Python can pack. Narrower formats are encoded through torch.
STRUCT_FORMATS = {
    torch.float64: (">d", ">Q", 64),
    torch.float32: (">f", ">I", 32),
}


@dataclass(frozen=True)
class Number:
    """One scalar, rendered every way a lesson might need it.

    ``value`` is the JSON number and is ``None`` for anything not finite, so
    a consumer that only wants to plot can read ``value`` and skip the rest,
    while a consumer that must not lose NaN reads ``special``.
    """

    # The JSON number. None when the value is NaN or infinite.
    value: float | None

    # "nan", "+infinity", "-infinity", "-0", or None for an ordinary float.
    special: str | None

    # Short human form: repr for a finite float, the tag otherwise.
    text: str

    # The exact decimal expansion, with no rounding. None when not finite.
    exact: str | None

    @property
    def is_finite(self) -> bool:
        return self.value is not None

    def as_dict(self) -> dict:
        return {
            "value": self.value,
            "special": self.special,
            "text": self.text,
            "exact": self.exact,
        }


def number(value) -> Number:
    """Wrap a Python or torch scalar for transport.

    Accepts a float, an int, a 0-d tensor or anything ``float()`` takes.
    """

    if isinstance(value, torch.Tensor):

        if value.numel() != 1:
            raise ValueError(
                f"number() takes a scalar; got a tensor of "
                f"{value.numel()} elements"
            )

        value = value.item()

    if value is None:
        raise ValueError("number() takes a scalar, not None")

    as_float = float(value)

    if math.isnan(as_float):
        return Number(value=None, special=NAN, text="NaN", exact=None)

    if math.isinf(as_float):

        if as_float > 0:
            return Number(
                value=None,
                special=POSITIVE_INFINITY,
                text="+Infinity",
                exact=None,
            )

        return Number(
            value=None,
            special=NEGATIVE_INFINITY,
            text="-Infinity",
            exact=None,
        )

    # Negative zero compares equal to zero and prints as -0.0, so it is
    # tagged: the sign is meaningful in every format that has a signed zero,
    # and meaningfully *absent* in the FNUZ formats.
    special = NEGATIVE_ZERO if _is_negative_zero(as_float) else None

    return Number(
        value=as_float,
        special=special,
        text=repr(as_float),
        exact=exact_decimal(as_float),
    )


def _is_negative_zero(value: float) -> bool:

    return value == 0.0 and math.copysign(1.0, value) < 0


def exact_decimal(value: float) -> str:
    """A float's exact value in decimal, with no rounding at all.

    Every binary float is a dyadic rational p / 2**k, and 1 / 2**k is
    5**k / 10**k, so the decimal expansion always terminates. ``Decimal``
    constructed from a float is exact by definition, so this is the value
    itself rather than a long approximation.

    The strings can be long — the smallest float64 subnormal needs 1,074
    decimal places — which is the point: that is genuinely the number.
    """

    if not math.isfinite(value):
        raise ValueError("Only a finite float has an exact decimal expansion")

    return format(Decimal(value), "f")


def exact_fraction(value: float) -> str:
    """A float as an exact fraction, for a derivation that reads better that
    way: 1.9921875 is clearer as 255/128 than as a decimal."""

    if not math.isfinite(value):
        raise ValueError("Only a finite float is a rational number")

    fraction = Fraction(value).limit_denominator(2**60)

    if fraction.denominator == 1:
        return str(fraction.numerator)

    return f"{fraction.numerator}/{fraction.denominator}"


# ---------------------------------------------------------------------------
# Bit patterns
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BitPattern:
    """A value's encoding, split on its field boundaries."""

    # The whole pattern, most significant bit first, no separators.
    bits: str

    sign_bits: str
    exponent_bits: str
    mantissa_bits: str

    # The same thing with spaces between fields, for display.
    grouped: str

    # Hexadecimal, zero-padded to the format's width.
    hexadecimal: str

    # The unsigned integer the pattern encodes.
    code: int

    def as_dict(self) -> dict:
        return {
            "bits": self.bits,
            "sign_bits": self.sign_bits,
            "exponent_bits": self.exponent_bits,
            "mantissa_bits": self.mantissa_bits,
            "grouped": self.grouped,
            "hexadecimal": self.hexadecimal,
            "code": self.code,
        }


def bit_pattern(
    code: int,
    total_bits: int,
    exponent_bits: int,
    mantissa_bits: int,
) -> BitPattern:
    """Split an integer code into sign, exponent and mantissa fields."""

    if code < 0 or code >= 1 << total_bits:
        raise ValueError(
            f"{code} does not fit in {total_bits} bits"
        )

    if 1 + exponent_bits + mantissa_bits != total_bits:
        raise ValueError(
            f"1 sign + {exponent_bits} exponent + {mantissa_bits} mantissa "
            f"bits is not {total_bits}"
        )

    bits = format(code, f"0{total_bits}b")

    sign = bits[:1]
    exponent = bits[1 : 1 + exponent_bits]
    mantissa = bits[1 + exponent_bits :]

    return BitPattern(
        bits=bits,
        sign_bits=sign,
        exponent_bits=exponent,
        mantissa_bits=mantissa,
        grouped=f"{sign} {exponent} {mantissa}",
        hexadecimal="0x" + format(code, f"0{(total_bits + 3) // 4}X"),
        code=code,
    )


def code_of(value: float, dtype: torch.dtype) -> int:
    """The integer a value encodes to in ``dtype``, by reinterpretation.

    Uses ``struct`` for float64 and float32 because it is exact and needs no
    device, and torch's own view for the narrower dtypes, so the answer comes
    from the same conversion the engine would perform rather than from a
    reimplementation of it.
    """

    if dtype in STRUCT_FORMATS:

        float_format, int_format, _bits = STRUCT_FORMATS[dtype]

        return struct.unpack(int_format, struct.pack(float_format, value))[0]

    tensor = torch.tensor([value], dtype=torch.float64).to(dtype)

    width = tensor.element_size()

    if width == 1:
        return int(tensor.view(torch.uint8).item())

    if width == 2:
        # No torch.uint16 to view through, so read the two bytes.
        low, high = tensor.view(torch.uint8).tolist()
        return int(low) | (int(high) << 8)

    raise ValueError(
        f"No bit-level encoding is available for {dtype}"
    )


def sequence(values, limit: int | None = None) -> list[dict]:
    """Wrap an iterable of scalars, optionally truncated.

    Truncation is the caller's decision and is visible in the length of the
    result; this never silently drops values.
    """

    items = list(values)

    if limit is not None:
        items = items[:limit]

    return [number(item).as_dict() for item in items]


def tensor_values(tensor: torch.Tensor, limit: int | None = None) -> list[dict]:
    """Wrap a tensor's elements in row-major order."""

    flat = tensor.detach().reshape(-1)

    if limit is not None:
        flat = flat[:limit]

    return sequence(flat.tolist())


def optional(value) -> dict | None:
    """Wrap a value that may legitimately be absent.

    ``None`` means "this quantity does not apply here" — a per-tensor payload
    has no group size, a symmetric format has no zero point — which is a
    different statement from NaN, and is kept distinct from it.
    """

    return None if value is None else number(value).as_dict()
