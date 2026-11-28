"""FP8: the format specifications, the two conversion backends, and the
codec that picks between them.

    from ...quantization.fp8 import Fp8Codec

    codec = Fp8Codec(PrecisionType.FP8_E5M2)
    codes = codec.encode(weights)      # native on CPU, software on MPS
    values = codec.decode(codes)       # either representation

The split is deliberate: ``format`` knows what E5M2 *means* and nothing
about torch's dtypes, ``native`` and ``software`` each implement conversion
one way, ``storage`` describes the two payload representations, and ``codec``
chooses and reports. A gap in one backend therefore cannot distort the
format's own definition, which is what makes the software path testable
against the native one.
"""

from .codec import NATIVE, SOFTWARE, Fp8Codec, Fp8Support
from .format import (
    E4M3,
    E4M3FNUZ,
    E5M2,
    E5M2FNUZ,
    FP8_FORMATS,
    Fp8Format,
    OverflowBehaviour,
    format_for,
    is_fp8,
)
from .native import NativeFp8Backend
from .software import SoftwareFp8Backend
from .storage import ENCODED_DTYPE, Fp8Storage, classify, payload_bytes, raw_bytes

__all__ = [
    "E4M3",
    "E4M3FNUZ",
    "E5M2",
    "E5M2FNUZ",
    "ENCODED_DTYPE",
    "FP8_FORMATS",
    "Fp8Codec",
    "Fp8Format",
    "Fp8Storage",
    "Fp8Support",
    "NATIVE",
    "NativeFp8Backend",
    "OverflowBehaviour",
    "SOFTWARE",
    "SoftwareFp8Backend",
    "classify",
    "format_for",
    "is_fp8",
    "payload_bytes",
    "raw_bytes",
]
