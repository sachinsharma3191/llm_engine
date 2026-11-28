"""FP8 conversion in software, for backends with no FP8 kernels.

Produces the *same bytes* the native kernel would, which is the only useful
definition of correct here, and is tested that way: every one of the 256
codes, every representable value, every midpoint between neighbouring values
and both overflow boundaries are compared against the CPU's native
conversion.

How the encoder works
---------------------
Two facts about these layouts collapse the whole problem into one search:

1. For a positive value, the magnitude rises monotonically with the code. So
   the ascending table of magnitudes is indexed *by its own code*, and
   finding the nearest representable magnitude is finding its index.
2. Round-to-nearest-even therefore means "on an exact tie, take the even
   index", because the index is the code and the code's low bit is the
   mantissa's low bit.

So: take the magnitude, find the bracketing pair with one ``bucketize`` over
a table of at most 129 entries, pick the nearer and break ties toward the
even index, then put the sign back. Overflow needs no branch of its own: a
non-saturating format's table carries one extra entry holding the value it
would represent next, so rounding up to that sentinel *is* overflow, with the
tie at the boundary resolved by the same rule. Only three things are applied
afterwards, because they are not nearest-value questions at all: saturation
(a clamp before the search), NaN inputs, and the FNUZ rule that a magnitude
rounding to zero must encode as ``0x00``, since ``0x80`` is that format's NaN
rather than its negative zero.

Cost and placement
------------------
Every step is a vectorized tensor operation over the input, with no Python
loop over values and no N x 256 distance matrix: the search is one bucketize
against a table of at most 129 entries, so the working set is the input plus
a handful of same-shape temporaries.

The tables are built from the format specification on the CPU and then moved
once per device, cached by (format, device, dtype) and shared by every
instance. The input is never moved: the tables come to the data.
"""

import math
from typing import ClassVar

import torch

from .format import (
    NAN,
    NEGATIVE_INFINITY,
    POSITIVE_INFINITY,
    Fp8Format,
    OverflowBehaviour,
)
from .storage import ENCODED_DTYPE

SIGN_BIT = 0x80

# Comparing a value against a midpoint has to be exact, or a value just
# below a midpoint could round as if it were on it. Every FP8 value and every
# midpoint between two of them is exactly representable in float32, so
# float32 is exact for a float32, float16 or bfloat16 input, and the search
# below is the only rounding those inputs undergo.
#
# A float64 input is narrowed to float32 first, which rounds it twice. That
# is deliberate: it is what this build's native conversion does, and a
# format that encoded differently depending on whether the device had a
# kernel would be worse than a format that rounds a float64 source
# marginally less well. The divergence can only appear within 2**-24
# relative of an FP8 midpoint, and FP8 carries at most four significant
# bits. It is asserted in the tests rather than left to be discovered.
WORK_DTYPE = torch.float32

# Kept under the old name for callers that imported it.
DEFAULT_WORK_DTYPE = WORK_DTYPE


class SoftwareFp8Backend:
    """FP8 encode/decode built from the format specification alone."""

    name = "software"

    # (format name, device, work dtype) -> (magnitudes, decode values).
    # Class level: the registry hands out a fresh quantizer per call, and
    # rebuilding a table per call would dominate the cost of using it.
    _TABLES: ClassVar[dict[tuple, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __init__(self, fp8_format: Fp8Format):

        self.format = fp8_format

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def unavailable_reason(self, device: torch.device) -> str | None:
        """None on every backend: this path needs only uint8 and bucketize.

        Present so the two backends answer the same question the same way.
        """

        return None

    def is_available(self, device: torch.device) -> bool:

        return True

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------

    def _tables(
        self,
        device: torch.device,
        work_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(ascending magnitudes, 256 decoded values) for this device."""

        key = (self.format.precision.value, str(device), str(work_dtype))

        cached = SoftwareFp8Backend._TABLES.get(key)

        if cached is not None:
            return cached

        magnitudes = torch.tensor(
            self.format.magnitude_table(),
            dtype=work_dtype,
            device=device,
        )

        decoded = torch.tensor(
            [_as_float(value) for value in self.format.decode_table()],
            dtype=torch.float32,
            device=device,
        )

        cached = (magnitudes, decoded)

        SoftwareFp8Backend._TABLES[key] = cached

        return cached

    def magnitudes(self, device=None, work_dtype=DEFAULT_WORK_DTYPE):
        """The ascending magnitude table, for tests and reporting."""

        return self._tables(
            device or torch.device("cpu"),
            work_dtype,
        )[0]

    def decode_values(self, device=None):
        """The 256-entry decode table, for tests and reporting."""

        return self._tables(
            device or torch.device("cpu"),
            DEFAULT_WORK_DTYPE,
        )[1]

    @staticmethod
    def clear_cache() -> None:

        SoftwareFp8Backend._TABLES.clear()

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """Round ``values`` to this format, returning uint8 codes.

        The result stays on the input's device and keeps its shape.
        """

        if not isinstance(values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")

        fmt = self.format

        magnitudes, _ = self._tables(values.device, WORK_DTYPE)

        source = values.to(WORK_DTYPE)

        magnitude = source.abs()

        # signbit, not < 0: -0.0 and a magnitude that rounds to zero from
        # below both have to keep their sign in the signed-zero formats.
        negative = torch.signbit(source)

        if fmt.overflow is OverflowBehaviour.SATURATE:
            # Unconditional, so +-inf lands on the largest finite value too.
            magnitude = magnitude.clamp(max=fmt.max_finite)

        last_index = magnitudes.numel() - 1

        # bucketize(..., right=True) - 1 is the largest index whose
        # magnitude is <= this one. contiguous() because bucketize would
        # copy a non-contiguous input anyway.
        lower = (
            torch.bucketize(magnitude.contiguous(), magnitudes, right=True) - 1
        ).clamp(0, last_index)

        upper = (lower + 1).clamp(max=last_index)

        distance_down = magnitude - magnitudes[lower]
        distance_up = magnitudes[upper] - magnitude

        # Ties go to the even index, which is the even code, which is the
        # mantissa whose low bit is zero: round-to-nearest-even.
        take_upper = (distance_up < distance_down) | (
            (distance_up == distance_down) & (lower % 2 == 1)
        )

        code = torch.where(take_upper, upper, lower).to(ENCODED_DTYPE)

        sign = negative.to(ENCODED_DTYPE) * SIGN_BIT

        if fmt.has_signed_zero:
            encoded = torch.bitwise_or(code, sign)

        else:
            # FNUZ has no negative zero: 0x80 is its NaN, so a magnitude
            # that rounds to zero must stay 0x00 whatever its sign.
            encoded = torch.where(
                code == 0,
                code,
                torch.bitwise_or(code, sign),
            )

        return self._apply_nan(encoded, source, sign)

    def _apply_nan(
        self,
        encoded: torch.Tensor,
        source: torch.Tensor,
        sign: torch.Tensor,
    ) -> torch.Tensor:
        """NaN inputs, which are not a nearest-value question."""

        fmt = self.format

        is_nan = torch.isnan(source)

        if not bool(is_nan.any()):
            return encoded

        nan_code = torch.full_like(encoded, fmt.nan_code)

        if fmt.nan_is_signed:
            nan_code = torch.bitwise_or(nan_code, sign)

        return torch.where(is_nan, nan_code, encoded)

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def decode(self, payload: torch.Tensor) -> torch.Tensor:
        """Turn uint8 codes back into float32 values.

        A table lookup, so it works on any backend and costs one gather.
        """

        if payload.dtype is not ENCODED_DTYPE:
            raise TypeError(
                f"a software FP8 payload is {ENCODED_DTYPE}, not "
                f"{payload.dtype}"
            )

        _, decoded = self._tables(payload.device, DEFAULT_WORK_DTYPE)

        return decoded[payload.long()]


def _as_float(value) -> float:
    """A decode-table entry as a float, markers included."""

    if value == NAN:
        return math.nan

    if value == POSITIVE_INFINITY:
        return math.inf

    if value == NEGATIVE_INFINITY:
        return -math.inf

    return value
