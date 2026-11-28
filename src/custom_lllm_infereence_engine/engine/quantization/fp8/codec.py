"""Choosing between the native and the software FP8 path, per device.

The rule is one line: use the backend's own kernel where it has one, and the
software encoder where it does not. Everything else in this module exists to
say *which* was used and *why*, because a number produced by an emulated
conversion and a number produced by a hardware one should never be reported
as the same kind of fact.

On this machine, with this PyTorch build:

* CPU converts all four formats natively.
* MPS converts E4M3 natively and needs software for E5M2, E4M3FNUZ and
  E5M2FNUZ.

So the same format is native on one device and emulated on another within a
single process, and a payload encoded either way decodes to the same values.

What this does not give you
---------------------------
Nothing here makes FP8 *arithmetic* happen. Both paths convert; the matmul
still runs in float32 after decoding. ``Fp8Support.computation`` is probed
separately and is the only field that speaks to that, and even a true there
means the maths runs, not that dedicated hardware ran it.
"""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)

from .format import Fp8Format, format_for
from .native import NativeFp8Backend
from .software import SoftwareFp8Backend
from .storage import ENCODED_DTYPE, Fp8Storage, classify

NATIVE = "native"
SOFTWARE = "software"


@dataclass(frozen=True)
class Fp8Support:
    """What a device can do with one FP8 format, level by level.

    The levels answer different questions and are deliberately not collapsed
    into a single boolean:

    * ``native_storage`` — a tensor of the FP8 dtype can exist here.
    * ``encoded_storage`` — the uint8 encoding can exist here. True
      everywhere; stated so a report never has to imply it.
    * ``native_conversion`` — the backend has conversion kernels.
    * ``software_conversion`` — the software codec can convert here.
    * ``computation`` — arithmetic in the FP8 dtype runs, by probe.
    * ``model_execution`` — a model's weights can be *held and run* in this
      format by this engine. False for every FP8 format: the engine stores
      and reconstructs FP8, it does not execute in it.
    * ``native_acceleration`` — None, always. PyTorch exposes no way to ask
      whether an operation reached dedicated hardware, so any answer here
      would be a guess.
    """

    precision: PrecisionType
    device: str

    native_storage: bool
    encoded_storage: bool

    native_conversion: bool
    software_conversion: bool

    computation: bool
    model_execution: bool

    native_acceleration: None

    backend: str
    reason: str | None

    @property
    def usable(self) -> bool:
        """Whether this engine can quantize to this format here at all."""

        return self.native_conversion or self.software_conversion

    @property
    def is_emulated(self) -> bool:
        return self.backend == SOFTWARE

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "device": self.device,
            "native_storage": self.native_storage,
            "encoded_storage": self.encoded_storage,
            "native_conversion": self.native_conversion,
            "software_conversion": self.software_conversion,
            "computation": self.computation,
            "model_execution": self.model_execution,
            "native_acceleration": self.native_acceleration,
            "backend": self.backend,
            "reason": self.reason,
        }


class Fp8Codec:
    """One FP8 format, converted by whichever backend this device has."""

    def __init__(self, precision: PrecisionType):

        self.format: Fp8Format = format_for(precision)

        self.precision = self.format.precision

        self.native = NativeFp8Backend(self.format)
        self.software = SoftwareFp8Backend(self.format)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def backend_for(self, device: torch.device):
        """The backend this device will use."""

        if self.native.is_available(device):
            return self.native

        return self.software

    def backend_name(self, device: torch.device) -> str:

        return self.backend_for(device).name

    def storage_for(self, device: torch.device) -> Fp8Storage:
        """Which representation this device's payloads come back in."""

        if self.native.is_available(device):
            return Fp8Storage.NATIVE_DTYPE

        return Fp8Storage.ENCODED_UINT8

    def storage_dtype_for(self, device: torch.device) -> torch.dtype:

        if self.native.is_available(device):
            dtype = self.native.dtype

            assert dtype is not None

            return dtype

        return ENCODED_DTYPE

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """Encode on the values' own device, by the available backend.

        The input is never moved: a device without native kernels gets the
        software path, not a trip to the CPU and back.
        """

        return self.backend_for(values.device).encode(values)

    def encode_in_software(self, values: torch.Tensor) -> torch.Tensor:
        """Force the software path, for comparison against the native one."""

        return self.software.encode(values)

    def decode(self, payload: torch.Tensor) -> torch.Tensor:
        """Decode either representation back to float32.

        Dispatches on the payload's own dtype rather than on the device, so a
        payload encoded natively on one device and a payload encoded in
        software on another are both read correctly.
        """

        if classify(payload) is Fp8Storage.ENCODED_UINT8:
            return self.software.decode(payload)

        return self.native.decode(payload)

    def raw_codes(self, payload: torch.Tensor) -> torch.Tensor:
        """The payload's 256-valued codes, whichever representation it is in."""

        from .storage import raw_bytes

        return raw_bytes(payload)

    # ------------------------------------------------------------------
    # Capability reporting
    # ------------------------------------------------------------------

    def support(self, device: torch.device) -> Fp8Support:
        """Probe every level of support for this format on this device."""

        reason = self.native.unavailable_reason(device)

        native_conversion = reason is None

        native_storage = native_conversion or _can_allocate(
            self.native.dtype,
            device,
        )

        computation = False

        if native_conversion:
            # A real matmul in the dtype; returns False when the backend has
            # no kernel for it rather than raising.
            computation = PrecisionManager.probe_precision(
                device,
                self.precision,
            )

        backend = NATIVE if native_conversion else SOFTWARE

        return Fp8Support(
            precision=self.precision,
            device=str(device),
            native_storage=native_storage,
            encoded_storage=True,
            native_conversion=native_conversion,
            software_conversion=True,
            computation=computation,
            # The engine reconstructs FP8 weights into float32 to run them;
            # it has no FP8 execution path, so this is False by construction
            # rather than by probe.
            model_execution=False,
            native_acceleration=None,
            backend=backend,
            reason=reason,
        )


def _can_allocate(dtype: torch.dtype | None, device: torch.device) -> bool:

    if dtype is None:
        return False

    from custom_lllm_infereence_engine.engine.quantization.capabilities import (
        QuantizationCapabilities,
    )

    try:
        torch.zeros(1, dtype=dtype, device=device)

    except Exception as error:
        if QuantizationCapabilities._means_unsupported(error):
            return False
        raise

    return True
