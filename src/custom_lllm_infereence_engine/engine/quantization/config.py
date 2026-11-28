from dataclasses import dataclass
from enum import Enum

import torch


class QuantizationGranularity(str, Enum):

    PER_TENSOR = "per_tensor"
    PER_CHANNEL = "per_channel"
    PER_GROUP = "per_group"


@dataclass(frozen=True)
class QuantizationConfig:

    granularity: QuantizationGranularity = QuantizationGranularity.PER_TENSOR

    channel_axis: int = 0

    group_size: int = 128

    scale_dtype: torch.dtype = torch.float32

    def __post_init__(self):

        object.__setattr__(
            self,
            "granularity",
            QuantizationGranularity(self.granularity),
        )

        if type(self.channel_axis) is not int:
            raise ValueError("channel_axis must be an integer")

        if type(self.group_size) is not int or self.group_size <= 0:
            raise ValueError("group_size must be a positive integer")

        if self.scale_dtype not in {
            torch.float32,
            torch.float16,
            torch.bfloat16,
        }:
            raise ValueError("Unsupported scale dtype")
