
import torch

from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityLayout,
)


class ScalingManager:

    @staticmethod
    def _validate(
        grouped: torch.Tensor,
    ) -> None:

        if grouped.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional grouped tensor"
            )

        if grouped.numel() == 0:
            raise ValueError(
                "Grouped tensor cannot be empty"
            )

        if not grouped.is_floating_point():
            raise ValueError(
                "Expected floating-point values"
            )

        if not torch.isfinite(grouped).all().item():
            raise ValueError(
                "Input contains NaN or infinity"
            )

    @staticmethod
    def _store_scale(
        scale: torch.Tensor,
        scale_dtype: torch.dtype,
    ) -> torch.Tensor:

        minimum = torch.finfo(
            scale_dtype
        ).tiny

        scale = scale.clamp_min(minimum)

        stored = scale.to(scale_dtype)

        if not torch.isfinite(stored).all().item():

            raise ValueError(
                "Scale cannot be represented in requested dtype"
            )

        return stored

    @staticmethod
    def symmetric_scale(
        grouped: torch.Tensor,
        qmax: float,
        scale_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:

        ScalingManager._validate(grouped)

        if qmax <= 0:
            raise ValueError(
                "qmax must be positive"
            )

        maximum = grouped.abs().amax(
            dim=1,
            keepdim=True,
        )

        scale = torch.where(
            maximum == 0,
            torch.ones_like(maximum),
            maximum / qmax,
        )

        return ScalingManager._store_scale(
            scale,
            scale_dtype,
        )

    @staticmethod
    def asymmetric_scale(
        grouped: torch.Tensor,
        qmin: int,
        qmax: int,
        layout: GranularityLayout,
        scale_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        ScalingManager._validate(grouped)

        if qmax <= qmin:
            raise ValueError(
                "Invalid quantization range"
            )

        if grouped.shape != (
            layout.num_groups,
            layout.elements_per_group,
        ):
            raise ValueError(
                "Grouped tensor does not match layout"
            )

        if layout.padding_per_channel:

            positions = torch.arange(
                layout.elements_per_group,
                device=grouped.device,
            )

            group_offsets = (
                torch.arange(
                    layout.num_groups,
                    device=grouped.device,
                )
                % layout.groups_per_channel
            ) * layout.elements_per_group

            valid = (
                group_offsets[:, None]
                + positions[None, :]
                < layout.elements_per_channel
            )

            minimum = grouped.masked_fill(
                ~valid,
                float("inf"),
            ).amin(dim=1, keepdim=True)

            maximum = grouped.masked_fill(
                ~valid,
                float("-inf"),
            ).amax(dim=1, keepdim=True)

        else:

            minimum = grouped.amin(
                dim=1,
                keepdim=True,
            )

            maximum = grouped.amax(
                dim=1,
                keepdim=True,
            )

        # Include zero in the representable range.
        minimum = minimum.clamp_max(0)
        maximum = maximum.clamp_min(0)

        value_range = maximum - minimum

        scale = torch.where(
            value_range == 0,
            torch.ones_like(value_range),
            value_range / (qmax - qmin),
        )

        stored_scale = ScalingManager._store_scale(
            scale,
            scale_dtype,
        )

        compute_scale = stored_scale.to(
            grouped.dtype
        )

        zero_point = torch.round(
            qmin - minimum / compute_scale
        ).clamp(
            qmin,
            qmax,
        ).to(torch.int32)

        return stored_scale, zero_point

    @staticmethod
    def normalize(
        grouped: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:

        return grouped / scale.to(
            grouped.dtype
        )

    @staticmethod
    def denormalize(
        grouped: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:

        return grouped * scale.to(
            grouped.dtype
        )
