"""Hardware capability detection for quantization formats.

A dtype existing in ``torch`` says nothing about whether a backend can use it:
this PyTorch build defines ``torch.float8_e5m2`` and ``torch.float64`` but the
MPS backend implements neither. Capability is therefore established by probing
the device, not by ``hasattr``.

The probe is deliberately narrow. It allocates two elements, converts them to
the candidate dtype and converts back, which is exactly what the quantizers'
storage path does and nothing more. Only failures that name a missing backend
implementation are reported as unsupported; anything else propagates, so a bug
in a quantizer is never mistaken for absent hardware support.
"""

from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)

# Substrings backends use when they simply do not implement a dtype.
UNSUPPORTED_MARKERS = (
    "undefined type",
    "not implemented",
    "cannot convert",
    "not supported",
    "unsupported",
    "no kernel",
)

# Exception types that always mean "this backend cannot do it".
UNSUPPORTED_TYPES = (NotImplementedError,)

NATIVE = "native"
EMULATED = "emulated"


class QuantizationCapabilities:
    """Answers whether a precision can run on a device, and why not."""

    # (device type, dtype name) -> reason string, or None when usable.
    _dtype_cache: dict[tuple[str, str], str | None] = {}

    # ------------------------------------------------------------------
    # dtype level
    # ------------------------------------------------------------------

    @staticmethod
    def probe_dtype(
        dtype_name: str,
        device: torch.device,
    ) -> str | None:
        """Return None when the dtype round-trips on this device.

        Results are cached per (device type, dtype name); the probe is a
        two-element allocation, but it is on the quantizer hot path through
        is_supported() and must not be repeated.
        """

        key = (device.type, dtype_name)

        if key in QuantizationCapabilities._dtype_cache:
            return QuantizationCapabilities._dtype_cache[key]

        reason = QuantizationCapabilities._run_probe(dtype_name, device)

        QuantizationCapabilities._dtype_cache[key] = reason

        return reason

    @staticmethod
    def _run_probe(
        dtype_name: str,
        device: torch.device,
    ) -> str | None:

        dtype = getattr(torch, dtype_name, None)

        if not isinstance(dtype, torch.dtype):
            return f"torch {torch.__version__} does not define " f"torch.{dtype_name}"

        try:
            probe = torch.zeros(
                2,
                dtype=torch.float32,
                device=device,
            ).to(dtype)

            # Dequantization always converts back out of the storage dtype.
            probe.float()

        except Exception as error:

            if not QuantizationCapabilities._means_unsupported(error):
                raise

            return (
                f"torch.{dtype_name} is not implemented on the "
                f"{device.type} backend "
                f"({type(error).__name__}: {error})"
            )

        return None

    @staticmethod
    def _means_unsupported(error: Exception) -> bool:

        if isinstance(error, UNSUPPORTED_TYPES):
            return True

        text = str(error).lower()

        return any(marker in text for marker in UNSUPPORTED_MARKERS)

    # ------------------------------------------------------------------
    # precision level
    # ------------------------------------------------------------------

    @staticmethod
    def get_unsupported_reason(
        precision: PrecisionType,
        device: torch.device,
    ) -> str | None:
        """Return None when the precision is usable on this device.

        Otherwise return a human-readable reason naming the dtype and backend
        that could not be used.
        """

        precision = PrecisionType(precision)

        quantizer = QuantizationCapabilities._quantizer_for(precision)

        for dtype_name in quantizer.required_dtypes():

            reason = QuantizationCapabilities.probe_dtype(dtype_name, device)

            if reason is not None:
                return reason

        return None

    @staticmethod
    def is_supported(
        precision: PrecisionType,
        device: torch.device,
    ) -> bool:

        return (
            QuantizationCapabilities.get_unsupported_reason(precision, device) is None
        )

    @staticmethod
    def implementation(precision: PrecisionType) -> str:
        """ "native" when the storage dtype is a real torch dtype, else
        "emulated" for the software-packed formats."""

        precision = PrecisionType(precision)

        return QuantizationCapabilities._quantizer_for(precision).implementation

    @staticmethod
    def implementation_on(
        precision: PrecisionType,
        device: torch.device,
    ) -> str:
        """Which backend this device would use for this precision.

        ``implementation`` answers for the format; this answers for one
        device. They differ for FP8, which is native on the CPU here and
        emulated on MPS for three of its four variants.
        """

        precision = PrecisionType(precision)

        return QuantizationCapabilities._quantizer_for(
            precision
        ).implementation_for(device)

    @staticmethod
    def supported_precisions(device: torch.device) -> list[PrecisionType]:

        return [
            precision
            for precision in PrecisionType
            if QuantizationCapabilities.is_supported(precision, device)
        ]

    @staticmethod
    def clear_cache() -> None:

        QuantizationCapabilities._dtype_cache.clear()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    @staticmethod
    def _quantizer_for(precision: PrecisionType):
        # Imported lazily: the registry imports every quantizer, and the
        # quantizers import this module.
        from custom_lllm_infereence_engine.engine.quantization.registry import (
            QuantizerRegistry,
        )

        return QuantizerRegistry.get(precision)


class SupportLevel(str, Enum):
    """How far a backend can take a precision.

    The levels are cumulative: computation implies conversion, which implies
    storage.
    """

    # The dtype does not exist, or no tensor of it can be allocated here.
    UNSUPPORTED = "unsupported"

    # A tensor of this dtype can exist on the device.
    STORAGE = "storage"

    # ...and values can be converted into and out of it, which is all a
    # quantizer's storage path needs.
    CONVERSION = "conversion"

    # ...and arithmetic actually runs in it.
    COMPUTATION = "computation"


@dataclass(frozen=True)
class SupportReport:
    """What a backend can do with a precision, level by level.

    ``native_acceleration`` is deliberately always None. PyTorch exposes no
    way to ask whether an operation is dispatched to dedicated hardware units
    rather than emulated in software over a wider type, so claiming it either
    way would be a guess. A computation probe that succeeds says the maths
    runs, not that it runs fast.
    """

    precision: PrecisionType
    device: str

    storage: bool
    conversion: bool
    computation: bool

    native_acceleration: None

    level: SupportLevel
    reason: str | None

    # --- how, not just whether ---------------------------------------
    #
    # ``conversion`` says the engine can convert here. These say by which
    # route, which is a different claim: a value converted by the software
    # codec is bit-identical to one converted by a kernel, and still was not
    # converted by hardware.

    # A tensor of the precision's own torch dtype can exist here.
    native_storage: bool = False

    # The uint8 encoding can exist here. True on every backend.
    encoded_storage: bool = True

    # The backend has its own conversion kernels for the dtype.
    native_conversion: bool = False

    # This package can convert without those kernels.
    software_conversion: bool = False

    # A model's weights can be held and run in this format by this engine.
    # False for every quantization format: the engine reconstructs weights
    # to run them.
    model_execution: bool = False

    # "native" or "emulated": which path this device would take.
    backend: str = NATIVE

    @property
    def is_usable_for_storage(self) -> bool:
        """Enough for a quantizer: encode, keep, decode."""

        return self.conversion

    @property
    def is_emulated(self) -> bool:
        return self.backend == EMULATED

    def as_dict(self) -> dict:
        return {
            "precision": self.precision.value,
            "device": self.device,
            "storage": self.storage,
            "conversion": self.conversion,
            "computation": self.computation,
            "native_acceleration": self.native_acceleration,
            "level": self.level.value,
            "reason": self.reason,
            "native_storage": self.native_storage,
            "encoded_storage": self.encoded_storage,
            "native_conversion": self.native_conversion,
            "software_conversion": self.software_conversion,
            "model_execution": self.model_execution,
            "backend": self.backend,
        }


def describe_support(
    precision: PrecisionType,
    device: torch.device,
) -> SupportReport:
    """Probe every level of support for one precision on one device.

    Composes the existing probes rather than adding new ones: the conversion
    answer is QuantizationCapabilities', and the computation answer is
    PrecisionManager's matmul probe.
    """

    precision = PrecisionType(precision)

    quantizer = QuantizationCapabilities._quantizer_for(precision)

    reason = QuantizationCapabilities.get_unsupported_reason(precision, device)

    conversion = reason is None

    native_storage = _can_allocate(precision, device)

    storage = conversion or native_storage

    native_conversion = PrecisionManager.supports_conversion(device, precision)

    software_conversion = quantizer.has_software_conversion

    computation = False

    if conversion and native_conversion:
        # PrecisionManager runs a real matmul; it returns False rather than
        # raising when the backend has no kernel for it. Probed only where
        # the dtype converts natively, and only where the engine can convert
        # at all: the levels are cumulative, and there is nothing to compute
        # with in a software payload, which holds uint8 codes.
        computation = PrecisionManager.probe_precision(device, precision)

    if computation:
        level = SupportLevel.COMPUTATION
    elif conversion:
        level = SupportLevel.CONVERSION
    elif storage:
        level = SupportLevel.STORAGE
    else:
        level = SupportLevel.UNSUPPORTED

    return SupportReport(
        precision=precision,
        device=str(device),
        storage=storage,
        conversion=conversion,
        computation=computation,
        native_acceleration=None,
        level=level,
        reason=reason,
        native_storage=native_storage,
        encoded_storage=True,
        native_conversion=native_conversion,
        software_conversion=software_conversion,
        model_execution=PrecisionManager.supports_model_execution(
            device,
            precision,
        ),
        backend=quantizer.implementation_for(device),
    )


def _can_allocate(precision: PrecisionType, device: torch.device) -> bool:
    """Whether a tensor of this precision's dtype can exist on the device.

    The packed formats have no torch dtype of their own, so storage for them
    means their uint8 payload, which every backend provides.
    """

    dtype = precision.dtype

    if dtype is None:
        return True

    try:
        torch.zeros(1, dtype=dtype, device=device)

    except Exception as error:
        if QuantizationCapabilities._means_unsupported(error):
            return False
        raise

    return True
