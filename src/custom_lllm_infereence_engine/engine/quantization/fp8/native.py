"""FP8 conversion through the backend's own kernels.

Nothing but ``Tensor.to(dtype)`` and the inverse, plus the probe that says
whether this backend has those kernels at all. This is the fast path and the
reference the software path is tested against; it is kept in its own module
so "is the native kernel available" and "what does the native kernel do"
cannot drift apart.

On this machine the answer differs per format and per device: the CPU
converts all four, while MPS converts only E4M3. That is the gap the software
backend fills.
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)

from .format import Fp8Format


class NativeFp8Backend:
    """The backend's FP8 conversion kernels, where they exist."""

    name = "native"

    def __init__(self, fp8_format: Fp8Format):

        self.format = fp8_format

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    @property
    def dtype(self) -> torch.dtype | None:
        """The torch dtype, or None if this build does not define it."""

        dtype = getattr(torch, self.format.dtype_name, None)

        return dtype if isinstance(dtype, torch.dtype) else None

    def unavailable_reason(self, device: torch.device) -> str | None:
        """Why this device cannot convert natively, or None when it can.

        Delegates to the shared dtype probe, so the answer is the same one
        the rest of the package's capability reporting uses and is cached
        with it.
        """

        if self.dtype is None:
            return (
                f"torch {torch.__version__} does not define "
                f"torch.{self.format.dtype_name}"
            )

        return QuantizationCapabilities.probe_dtype(
            self.format.dtype_name,
            device,
        )

    def is_available(self, device: torch.device) -> bool:

        return self.unavailable_reason(device) is None

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """Convert to the native FP8 dtype, on the values' own device."""

        dtype = self.dtype

        if dtype is None:
            raise RuntimeError(
                f"torch {torch.__version__} does not define "
                f"torch.{self.format.dtype_name}"
            )

        return values.to(dtype)

    def decode(self, payload: torch.Tensor) -> torch.Tensor:
        """Convert back out of the native FP8 dtype, to float32."""

        return payload.float()
