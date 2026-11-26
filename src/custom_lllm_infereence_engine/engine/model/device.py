from dataclasses import dataclass
from enum import Enum

import torch


class DeviceType(str, Enum):
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


@dataclass(frozen=True)
class DeviceInfo:
    device_type: DeviceType
    device_name: str
    device_index: int | None = None
    total_memory_bytes: int | None = None


class DeviceManager:

    @staticmethod
    def detect_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device(DeviceType.CUDA.value)

        if torch.backends.mps.is_available():
            return torch.device(DeviceType.MPS.value)

        return torch.device(DeviceType.CPU.value)

    @staticmethod
    def is_available(device_type: DeviceType) -> bool:
        if device_type == DeviceType.CUDA:
            return torch.cuda.is_available()

        if device_type == DeviceType.MPS:
            return torch.backends.mps.is_available()

        if device_type == DeviceType.CPU:
            return True

    @staticmethod
    def get_device_info(device_name: torch.device) -> DeviceInfo:

        if device_name.type == DeviceType.CUDA.value:
            index = (
                device_name.index
                if device_name.index is not None
                else torch.cuda.current_device()
            )

            properties = torch.cuda.get_device_properties(index)

            return DeviceInfo(
                device_type=DeviceType.CUDA,
                device_name=properties.name,
                device_index=index,
                total_memory_bytes=properties.total_memory,
            )

        if device_name.type == DeviceType.MPS.value:
            return DeviceInfo(
                device_type=DeviceType.MPS,
                device_name="Apple Metal GPU",
                device_index=0,
                total_memory_bytes=None,
            )

        if device_name.type == DeviceType.CPU.value:
            return DeviceInfo(
                device_type=DeviceType.CPU,
                device_name="CPU",
                device_index=None,
                total_memory_bytes=None,
            )

        raise ValueError(f"Unsupported device: {device_name}")

    @staticmethod
    def synchronize(torch_device: torch.device) -> None:

        if torch_device.type == DeviceType.CUDA.value:
            torch.cuda.synchronize(torch_device)

        elif torch_device.type == DeviceType.MPS.value:
            torch.mps.synchronize()

        elif torch_device.type == DeviceType.CPU.value:
            return

        else:
            raise ValueError(f"Unsupported device: {torch_device}")


if __name__ == "__main__":
    device = DeviceManager.detect_device()

    print("Selected device:", device)

    print("CUDA:", DeviceManager.is_available(DeviceType.CUDA))
    print("MPS:", DeviceManager.is_available(DeviceType.MPS))
    print("CPU:", DeviceManager.is_available(DeviceType.CPU))

    info = DeviceManager.get_device_info(device)

    print("Device information:", info)

    x = torch.randn(1024, 1024, device=device)

    y = x @ x

    DeviceManager.synchronize(device)

    print("Execution device:", y.device)
    print("Synchronization successful")
