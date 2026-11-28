"""How an encoded FP8 payload is represented in memory.

Two representations, one byte per value either way:

* ``NATIVE_DTYPE`` — a tensor of ``torch.float8_e4m3fn`` or friends, produced
  by the backend's own conversion kernel.
* ``ENCODED_UINT8`` — the same 8-bit codes held in a ``uint8`` tensor,
  produced in software. Identical bytes; a different label on them.

Keeping the two apart matters for three reasons. A ``uint8`` payload must
never be read as a number — code 64 is the value 2.0, not 64. A native
payload cannot be decoded on a backend that has no kernel for its dtype,
while an encoded one can be decoded anywhere. And the two are
byte-comparable, which is how the software path is tested against the native
one rather than merely against itself.
"""

from enum import Enum

import torch


class Fp8Storage(str, Enum):
    """Which of the two representations a payload is in."""

    NATIVE_DTYPE = "native_dtype"
    ENCODED_UINT8 = "encoded_uint8"


# The dtype software-encoded codes are kept in. Unsigned, because the codes
# are bit patterns: int8 would make code 0x80 the number -128.
ENCODED_DTYPE = torch.uint8


def classify(payload: torch.Tensor) -> Fp8Storage:
    """Which representation a payload is in, by its dtype."""

    if payload.dtype is ENCODED_DTYPE:
        return Fp8Storage.ENCODED_UINT8

    if payload.dtype.is_floating_point and payload.element_size() == 1:
        return Fp8Storage.NATIVE_DTYPE

    raise TypeError(
        f"{payload.dtype} is neither an FP8 dtype nor the uint8 encoding"
    )


def raw_bytes(payload: torch.Tensor) -> torch.Tensor:
    """The payload's bytes as uint8, whichever representation it is in.

    A reinterpreting view, not a conversion: the numbers do not change
    because they were never numbers.
    """

    if classify(payload) is Fp8Storage.ENCODED_UINT8:
        return payload

    return payload.view(ENCODED_DTYPE)


def payload_bytes(element_count: int) -> int:
    """Bytes an FP8 payload of this many values occupies, either way."""

    if element_count < 0:
        raise ValueError("element_count cannot be negative")

    return element_count
