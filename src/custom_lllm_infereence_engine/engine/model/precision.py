from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceType,
    DeviceManager,
)


class PrecisionType(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"


@dataclass(frozen=True)
class PrecisionInfo:
    precision_type: PrecisionType
    dtype: torch.dtype

    @staticmethod
    def get_bytes_per_parameter(dtype: torch.dtype) -> int:
        return torch.empty(
            (),
            dtype=dtype,
            device="cpu",
        ).element_size()


precision_mapping = {
    PrecisionType.FP32: PrecisionInfo(
        PrecisionType.FP32,
        torch.float32,
    ),
    PrecisionType.FP16: PrecisionInfo(
        PrecisionType.FP16,
        torch.float16,
    ),
    PrecisionType.BF16: PrecisionInfo(
        PrecisionType.BF16,
        torch.bfloat16,
    ),
}

# Static engine support policy for CPU and MPS.
# CUDA capabilities are evaluated at runtime.

device_precision_mapping = {
    DeviceType.CPU: {
        PrecisionType.FP16: True,
        PrecisionType.FP32: True,
        PrecisionType.BF16: True,
    },
    DeviceType.MPS: {
        PrecisionType.FP16: True,
        PrecisionType.FP32: True,
        PrecisionType.BF16: False,
    },
}


class PrecisionManager:

    @staticmethod
    def get_dtype(
        precision: PrecisionType,
    ) -> torch.dtype:

        return PrecisionManager.get_precision_info(precision).dtype

    @staticmethod
    def get_precision_info(
        precision: PrecisionType,
    ) -> PrecisionInfo:

        if precision not in precision_mapping:
            raise ValueError(f"Unsupported precision: {precision}")

        return precision_mapping[precision]

    @staticmethod
    def is_supported(
        device: torch.device,
        precision: PrecisionType,
    ) -> bool:

        device_type = DeviceType(device.type)

        # Validate precision.
        PrecisionManager.get_precision_info(precision)

        # Validate hardware availability.
        if not DeviceManager.is_available(device_type):
            return False

        # Static CPU and MPS support policy.
        if device_type in device_precision_mapping:
            return device_precision_mapping[device_type][precision]

        # Dynamic CUDA capability evaluation.
        if device_type == DeviceType.CUDA:

            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )

            # Validate GPU index.
            if not 0 <= index < torch.cuda.device_count():
                return False

            # FP32 does not require capability 7.0.
            if precision == PrecisionType.FP32:
                return True

            capability = torch.cuda.get_device_capability(index)

            # Conservative engine eligibility policy.
            if precision == PrecisionType.FP16:
                return capability >= (7, 0)

            if precision == PrecisionType.BF16:
                return capability >= (8, 0)

        return False

    @staticmethod
    def select_precision(
        device: torch.device,
        requested_precision: PrecisionType,
    ) -> PrecisionType:

        # Explicit precision is mandatory.
        requested_precision = PrecisionType(requested_precision)

        if not PrecisionManager.is_supported(
            device,
            requested_precision,
        ):
            raise ValueError(
                f"Precision {requested_precision.value} "
                f"is not supported on {device}"
            )

        return requested_precision

    @staticmethod
    def estimate_weight_memory(
        parameter_count: int,
        precision: PrecisionType,
    ) -> int:

        if parameter_count < 0:
            raise ValueError("Parameter count cannot be negative")

        precision_info = PrecisionManager.get_precision_info(precision)

        bytes_per_parameter = PrecisionInfo.get_bytes_per_parameter(
            precision_info.dtype
        )

        return bytes_per_parameter * parameter_count
