from dataclasses import dataclass
from math import prod

import torch
import torch.nn.functional as F

from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)


@dataclass(frozen=True)
class GranularityLayout:

    original_shape: tuple[int, ...]

    transformed_shape: tuple[int, ...]

    granularity: QuantizationGranularity

    channel_axis: int | None

    channels: int

    elements_per_channel: int

    groups_per_channel: int

    elements_per_group: int

    padding_per_channel: int

    @property
    def num_groups(self) -> int:

        return self.channels * self.groups_per_channel

    @property
    def original_numel(self) -> int:

        return prod(self.original_shape)

    @property
    def padded_numel(self) -> int:

        return self.num_groups * self.elements_per_group

    @property
    def total_padding(self) -> int:

        return self.padded_numel - self.original_numel


class GranularityManager:

    @staticmethod
    def prepare(
        tensor: torch.Tensor,
        config: QuantizationConfig,
    ) -> tuple[torch.Tensor, GranularityLayout]:

        if tensor.numel() == 0:
            raise ValueError("Cannot quantize an empty tensor")

        original_shape = tuple(tensor.shape)

        mode = config.granularity

        if mode == QuantizationGranularity.PER_TENSOR:

            grouped = tensor.reshape(1, -1)

            layout = GranularityLayout(
                original_shape=original_shape,
                transformed_shape=original_shape,
                granularity=mode,
                channel_axis=None,
                channels=1,
                elements_per_channel=tensor.numel(),
                groups_per_channel=1,
                elements_per_group=tensor.numel(),
                padding_per_channel=0,
            )

            return grouped, layout

        if tensor.ndim == 0:
            raise ValueError("Scalar tensors require per-tensor quantization")

        axis = config.channel_axis

        if not -tensor.ndim <= axis < tensor.ndim:
            raise ValueError(f"Invalid channel axis: {axis}")

        axis %= tensor.ndim

        if tensor.ndim == 1:

            # A vector has no second dimension to group along, so the whole
            # thing is one channel. Treating each element as its own channel
            # would make per-channel scaling cost one scale per weight, and
            # per-group scaling pad every element out to a full group.
            transformed_shape = (tensor.numel(),)

            channels = 1

            matrix = tensor.reshape(1, -1)

        else:

            transformed = tensor.movedim(axis, 0)

            transformed_shape = tuple(transformed.shape)

            channels = transformed.shape[0]

            matrix = transformed.reshape(
                channels,
                -1,
            )

        elements_per_channel = matrix.shape[1]

        if mode == QuantizationGranularity.PER_CHANNEL:

            layout = GranularityLayout(
                original_shape=original_shape,
                transformed_shape=transformed_shape,
                granularity=mode,
                channel_axis=axis,
                channels=channels,
                elements_per_channel=elements_per_channel,
                groups_per_channel=1,
                elements_per_group=elements_per_channel,
                padding_per_channel=0,
            )

            return matrix, layout

        group_size = config.group_size

        groups_per_channel = (elements_per_channel + group_size - 1) // group_size

        padded_width = groups_per_channel * group_size

        padding = padded_width - elements_per_channel

        if padding:

            matrix = F.pad(
                matrix,
                (0, padding),
                value=0,
            )

        grouped = matrix.reshape(
            -1,
            group_size,
        )

        layout = GranularityLayout(
            original_shape=original_shape,
            transformed_shape=transformed_shape,
            granularity=mode,
            channel_axis=axis,
            channels=channels,
            elements_per_channel=elements_per_channel,
            groups_per_channel=groups_per_channel,
            elements_per_group=group_size,
            padding_per_channel=padding,
        )

        return grouped, layout

    @staticmethod
    def restore(
        grouped: torch.Tensor,
        layout: GranularityLayout,
    ) -> torch.Tensor:

        if grouped.numel() != layout.padded_numel:

            raise ValueError("Grouped tensor size does not match layout")

        if layout.granularity == QuantizationGranularity.PER_TENSOR:

            return grouped.reshape(layout.original_shape)

        matrix = grouped.reshape(
            layout.channels,
            -1,
        )

        matrix = matrix[
            :,
            : layout.elements_per_channel,
        ]

        transformed = matrix.reshape(layout.transformed_shape)

        return transformed.movedim(
            0,
            layout.channel_axis,
        )
