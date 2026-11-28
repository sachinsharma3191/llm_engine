from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceType,
    DeviceManager,
)


class PrecisionType(str, Enum):
    FP64 = ("fp64", 64, "float64")
    FP32 = ("fp32", 32, "float32")
    FP16 = ("fp16", 16, "float16")
    BF16 = ("bf16", 16, "bfloat16")

    FP8_E4M3 = ("fp8_e4m3", 8, "float8_e4m3fn")

    FP8_E5M2 = ("fp8_e5m2", 8, "float8_e5m2")

    FP8_E4M3FNUZ = ("fp8_e4m3fnuz", 8, "float8_e4m3fnuz")

    FP8_E5M2FNUZ = ("fp8_e5m2fnuz", 8, "float8_e5m2fnuz")

    FP4_E2M1 = ("fp4_e2m1", 4, "float4_e2m1fn_x2")

    INT16 = ("int16", 16, "int16")
    INT32 = ("int32", 32, "int32")
    INT8 = ("int8", 8, "int8")
    INT4 = ("int4", 4, None)

    UINT8 = ("uint8", 8, "uint8")
    UINT4 = ("uint4", 4, None)

    NF4 = ("nf4", 4, None)

    def __new__(
        cls,
        value: str,
        bits: int,
        dtype_name: str | None,
    ):
        obj = str.__new__(cls, value)

        obj._value_ = value
        obj.bits = bits
        obj.dtype_name = dtype_name

        return obj

    @property
    def dtype(self) -> torch.dtype | None:
        if self.dtype_name is None:
            return None

        return getattr(
            torch,
            self.dtype_name,
            None,
        )

    @property
    def bytes_per_parameter(self) -> float:
        return self.bits / 8

    @property
    def requires_quantization(self) -> bool:
        return self.value.startswith(("int", "uint", "nf")) or self.bits == 4

    @property
    def requires_specialized_backend(self) -> bool:
        return self.bits <= 8

    @property
    def is_floating_point(self) -> bool:
        """Whether the format encodes a sign, exponent and mantissa."""

        return self.value.startswith(("fp", "bf"))

    @property
    def supports_direct_model_execution(self) -> bool:
        """Whether a model's weights can be *held and run* in this format.

        A separate question from whether a backend can store, convert or
        compute in it, and a stricter one. This engine's loader reads weights
        into a dtype and runs the model in that dtype, so a format qualifies
        only if a forward pass in it is meaningful:

        * The four wide floats qualify.
        * INT16 and INT32 do **not**, although both have a native dtype and
          working integer arithmetic on every backend here. Integer weights
          are codes that mean nothing without the scale that accompanies
          them, so running a model directly in int32 would multiply codes by
          activations. They remain available through the Quantization
          Manager, which keeps the scale with the codes.
        * Everything 8-bit and narrower needs an execution path this engine
          does not have (Q11), whatever the backend can convert.

        Nothing here withdraws a storage or arithmetic capability: those are
        reported by ``supports_storage`` and ``supports_computation``, which
        answer for INT16 and INT32 exactly as before.
        """

        if self.requires_quantization:
            return False

        if self.requires_specialized_backend:
            return False

        return True


@dataclass(frozen=True)
class PrecisionInfo:
    precision_type: PrecisionType
    dtype: torch.dtype | None

    bits: int

    requires_quantization: bool = False
    requires_specialized_backend: bool = False

    # Whether the floating-point loader may run a model in this format.
    supports_direct_model_execution: bool = False

    @property
    def bytes_per_parameter(self) -> float:
        return self.bits / 8

    @staticmethod
    def get_bytes_per_parameter(
        dtype: torch.dtype,
    ) -> int:
        return torch.empty(
            (),
            dtype=dtype,
            device="cpu",
        ).element_size()


class PrecisionManager:
    # Cache results of hardware capability tests.
    _support_cache: dict[tuple[str, PrecisionType], bool] = {}

    @staticmethod
    def get_precision_info(
        precision: PrecisionType,
    ) -> PrecisionInfo:

        precision = PrecisionType(precision)

        return PrecisionInfo(
            precision_type=precision,
            dtype=precision.dtype,
            bits=precision.bits,
            requires_quantization=(precision.requires_quantization),
            requires_specialized_backend=(precision.requires_specialized_backend),
            supports_direct_model_execution=(
                precision.supports_direct_model_execution
            ),
        )

    @staticmethod
    def get_dtype(
        precision: PrecisionType,
    ) -> torch.dtype:

        info = PrecisionManager.get_precision_info(precision)

        if info.dtype is None:
            raise ValueError(
                f"{info.precision_type.value} " "has no configured native PyTorch dtype"
            )

        return info.dtype

    @staticmethod
    def normalize_device(
        device: torch.device,
    ) -> torch.device:

        if device.type == "cuda":

            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )

            if not 0 <= index < torch.cuda.device_count():
                raise ValueError(f"Invalid CUDA device index: {index}")

            return torch.device("cuda", index)

        if device.type == "mps":

            if device.index not in (None, 0):
                raise ValueError(f"Invalid MPS device index: {device.index}")

            return torch.device("mps", 0)

        if device.type == "cpu":
            return torch.device("cpu")

        raise ValueError(f"Unsupported device: {device}")

    @staticmethod
    def probe_precision(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:

        precision = PrecisionType(precision)

        dtype = precision.dtype

        if dtype is None:
            return False

        try:

            with torch.inference_mode():

                # Create two small matrices.
                a = torch.ones(
                    (16, 16),
                    dtype=dtype,
                    device=device,
                )

                b = torch.ones(
                    (16, 16),
                    dtype=dtype,
                    device=device,
                )

                # Test actual computation.
                result = a @ b

                # Wait for device execution.
                DeviceManager.synchronize(device)

                # Verify output precision.
                if result.dtype != dtype:
                    return False

                # Verify output device.
                if result.device.type != device.type:
                    return False

                if device.index is not None and result.device.index != device.index:
                    return False

                # Verify numerical correctness.
                return bool((result.float() == 16).all().item())

        except torch.OutOfMemoryError:

            # Memory exhaustion does not mean
            # the precision is unsupported.
            raise

        except (
            RuntimeError,
            TypeError,
            NotImplementedError,
        ):

            return False

    # ------------------------------------------------------------------
    # Capability queries
    #
    # Four different questions, kept apart because they have four different
    # answers. INT32 on this machine can be stored, converted and computed
    # with, and still must not be a model's execution precision; FP8_E5M2 on
    # MPS can be stored and converted (in software) but not computed with.
    # Collapsing any of these into one boolean loses the distinction a
    # caller needs.
    # ------------------------------------------------------------------

    @staticmethod
    def supports_storage(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether a tensor of this precision's dtype can exist here."""

        precision = PrecisionType(precision)

        dtype = precision.dtype

        if dtype is None or not PrecisionManager._device_usable(device):
            return False

        try:
            torch.zeros(1, dtype=dtype, device=device)

        except (RuntimeError, TypeError, NotImplementedError):
            return False

        return True

    @staticmethod
    def supports_conversion(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether values convert into and out of the dtype here.

        What a quantizer's storage path needs, and nothing more. Note this is
        the *native* conversion: a format may still be convertible in
        software where this is False, which the quantization package reports.
        """

        precision = PrecisionType(precision)

        dtype = precision.dtype

        if dtype is None or not PrecisionManager._device_usable(device):
            return False

        try:
            torch.zeros(2, dtype=torch.float32, device=device).to(dtype).float()

        except (RuntimeError, TypeError, NotImplementedError):
            return False

        return True

    @staticmethod
    def supports_computation(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether arithmetic actually runs in the dtype here, by probe.

        True says the maths ran and was correct. It says nothing about
        whether dedicated hardware ran it; see ``native_acceleration``.
        """

        precision = PrecisionType(precision)

        if precision.dtype is None or not PrecisionManager._device_usable(device):
            return False

        try:
            device = PrecisionManager.normalize_device(device)

        except ValueError:
            return False

        cache_key = (str(device), precision)

        if cache_key not in PrecisionManager._support_cache:

            PrecisionManager._support_cache[cache_key] = (
                PrecisionManager.probe_precision(device, precision)
            )

        return PrecisionManager._support_cache[cache_key]

    @staticmethod
    def model_execution_rejection(
        device: torch.device,
        precision: PrecisionType,
    ) -> str | None:
        """Why this precision cannot be a model's execution precision.

        None when it can. Returned as a reason rather than a boolean so the
        loader can say which of the several reasons applied.
        """

        precision = PrecisionType(precision)

        if not PrecisionManager._device_usable(device):
            return f"the {device.type} backend is not available"

        if precision.dtype is None:
            return (
                f"{precision.value} has no native PyTorch dtype, so weights "
                "cannot be held in it"
            )

        if precision.requires_quantization:
            return (
                f"{precision.value} is a quantized format: its codes are "
                "meaningless without the scale stored beside them, so it is "
                "available through the Quantization Manager rather than as "
                "an execution precision"
            )

        if precision.requires_specialized_backend:
            return (
                f"{precision.value} needs a specialized execution backend "
                "that this engine does not implement"
            )

        try:
            normalized = PrecisionManager.normalize_device(device)

        except ValueError as error:
            return str(error)

        if not PrecisionManager.supports_computation(normalized, precision):
            return (
                f"the {device.type} backend cannot compute in "
                f"{precision.value}"
            )

        return None

    @staticmethod
    def supports_model_execution(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether the loader may run a model in this precision here.

        The strictest of the queries: the policy in
        ``PrecisionType.supports_direct_model_execution`` *and* a successful
        computation probe.
        """

        return (
            PrecisionManager.model_execution_rejection(device, precision)
            is None
        )

    @staticmethod
    def supports_quantized_model_execution(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether a model can be *executed* with quantized weights here.

        False for every precision and every device, by construction rather
        than by probe: this engine quantizes weights for storage and
        reconstructs them to run, and has no quantized execution path. The
        query exists so a caller can ask instead of assuming, and so the
        answer changes in one place if such a path is ever implemented
        (curriculum Q11).
        """

        PrecisionType(precision)

        return False

    @staticmethod
    def native_acceleration(
        device: torch.device,
        precision: PrecisionType,
    ) -> None:
        """Always None: not unknown-as-in-false, unknowable-as-in-unasked.

        PyTorch exposes no way to ask whether an operation was dispatched to
        a dedicated hardware unit or emulated over a wider type, so a
        boolean here would be a guess. A successful computation probe is
        reported by ``supports_computation`` and means only that the maths
        ran.
        """

        PrecisionType(precision)

        return None

    @staticmethod
    def _device_usable(device: torch.device) -> bool:

        try:
            return DeviceManager.is_available(DeviceType(device.type))

        except ValueError:
            raise

    @staticmethod
    def is_supported(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:
        """Whether the model loader accepts this precision on this device.

        Kept under its original name because that is what it has always
        meant to its callers -- ``select_precision`` and the loader behind it
        -- and it is now exactly ``supports_model_execution``. The one
        behavioural correction: INT16 and INT32 are refused, where they used
        to be accepted for having a wide native dtype. Code asking about a
        *backend* capability wants ``supports_storage``,
        ``supports_conversion`` or ``supports_computation`` instead.
        """

        return PrecisionManager.supports_model_execution(device, precision)

    @staticmethod
    def select_precision(
        device: torch.device,
        requested_precision: PrecisionType,
    ) -> PrecisionType:

        requested_precision = PrecisionType(requested_precision)

        rejection = PrecisionManager.model_execution_rejection(
            device,
            requested_precision,
        )

        if rejection is not None:
            raise ValueError(
                f"Precision {requested_precision.value} "
                f"is not supported by the current "
                f"model loader on {device}: {rejection}"
            )

        return requested_precision

    @staticmethod
    def estimate_weight_memory(
        parameter_count: int,
        precision: PrecisionType,
    ) -> int:

        if type(parameter_count) is not int:
            raise ValueError("Parameter count must be an integer")

        if parameter_count < 0:
            raise ValueError("Parameter count cannot be negative")

        precision = PrecisionType(precision)

        total_bits = parameter_count * precision.bits

        return (total_bits + 7) // 8

    @staticmethod
    def get_supported_precisions(
        device: torch.device,
    ) -> list[PrecisionType]:
        """The precisions the loader will run a model in, in enum order.

        Execution precisions, not storable or computable ones: the integer
        formats are absent here and present in the quantization package's
        own listing.
        """

        return [
            precision
            for precision in PrecisionType
            if PrecisionManager.is_supported(
                device,
                precision,
            )
        ]

    @staticmethod
    def discover_dtypes() -> dict[str, torch.dtype]:

        discovered = {}

        for name in dir(torch):

            value = getattr(torch, name)

            if isinstance(value, torch.dtype):
                discovered[name] = value

        return discovered

    @staticmethod
    def clear_cache() -> None:

        PrecisionManager._support_cache.clear()
