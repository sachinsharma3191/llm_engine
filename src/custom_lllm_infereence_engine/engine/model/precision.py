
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

    FP8_E4M3 = (
        "fp8_e4m3", 8, "float8_e4m3fn"
    )

    FP8_E5M2 = (
        "fp8_e5m2", 8, "float8_e5m2"
    )

    FP8_E4M3FNUZ = (
        "fp8_e4m3fnuz", 8, "float8_e4m3fnuz"
    )

    FP8_E5M2FNUZ = (
        "fp8_e5m2fnuz", 8, "float8_e5m2fnuz"
    )

    FP4_E2M1 = (
        "fp4_e2m1", 4, "float4_e2m1fn_x2"
    )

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

        return (
            self.value.startswith(("int", "uint", "nf"))
            or self.bits == 4
        )

    @property
    def requires_specialized_backend(self) -> bool:

        return self.bits <= 8


@dataclass(frozen=True)
class PrecisionInfo:

    precision_type: PrecisionType
    dtype: torch.dtype | None

    bits: int

    requires_quantization: bool = False
    requires_specialized_backend: bool = False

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
    _support_cache: dict[
        tuple[str, PrecisionType], bool
    ] = {}

    @staticmethod
    def get_precision_info(
        precision: PrecisionType,
    ) -> PrecisionInfo:

        precision = PrecisionType(precision)

        return PrecisionInfo(
            precision_type=precision,
            dtype=precision.dtype,
            bits=precision.bits,
            requires_quantization=(
                precision.requires_quantization
            ),
            requires_specialized_backend=(
                precision.requires_specialized_backend
            ),
        )

    @staticmethod
    def get_dtype(
        precision: PrecisionType,
    ) -> torch.dtype:

        info = PrecisionManager.get_precision_info(
            precision
        )

        if info.dtype is None:

            raise ValueError(
                f"{info.precision_type.value} "
                "has no configured native PyTorch dtype"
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

                raise ValueError(
                    f"Invalid CUDA device index: {index}"
                )

            return torch.device("cuda", index)

        if device.type == "mps":

            if device.index not in (None, 0):

                raise ValueError(
                    f"Invalid MPS device index: {device.index}"
                )

            return torch.device("mps", 0)

        if device.type == "cpu":

            return torch.device("cpu")

        raise ValueError(
            f"Unsupported device: {device}"
        )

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

                if (
                    device.index is not None
                    and result.device.index != device.index
                ):
                    return False

                # Verify numerical correctness.
                return bool(
                    (result.float() == 16).all().item()
                )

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

    @staticmethod
    def is_supported(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:

        precision = PrecisionType(precision)

        device_type = DeviceType(device.type)

        if not DeviceManager.is_available(device_type):
            return False

        if precision.dtype is None:
            return False

        # Specialized formats require additional
        # execution and quantization backends.
        if precision.requires_specialized_backend:
            return False

        try:

            device = PrecisionManager.normalize_device(
                device
            )

        except ValueError:

            return False

        cache_key = (
            str(device),
            precision,
        )

        if cache_key not in PrecisionManager._support_cache:

            supported = PrecisionManager.probe_precision(
                device,
                precision,
            )

            PrecisionManager._support_cache[
                cache_key
            ] = supported

        return PrecisionManager._support_cache[
            cache_key
        ]

    @staticmethod
    def select_precision(
        device: torch.device,
        requested_precision: PrecisionType,
    ) -> PrecisionType:

        requested_precision = PrecisionType(
            requested_precision
        )

        if not PrecisionManager.is_supported(
            device,
            requested_precision,
        ):

            raise ValueError(
                f"Precision {requested_precision.value} "
                f"is not supported by the current "
                f"model loader on {device}"
            )

        return requested_precision

    @staticmethod
    def estimate_weight_memory(
        parameter_count: int,
        precision: PrecisionType,
    ) -> int:

        if type(parameter_count) is not int:

            raise ValueError(
                "Parameter count must be an integer"
            )

        if parameter_count < 0:

            raise ValueError(
                "Parameter count cannot be negative"
            )

        precision = PrecisionType(precision)

        total_bits = (
            parameter_count * precision.bits
        )

        return (total_bits + 7) // 8

    @staticmethod
    def get_supported_precisions(
        device: torch.device,
    ) -> list[PrecisionType]:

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
