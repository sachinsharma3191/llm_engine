"""Benchmark execution profiles.

The full cross product of formats, granularities, outlier specs and layers is
enormous and mostly uninformative. A profile picks a slice of it: smoke to
check the machinery runs, standard for the comparison worth reading, and
exhaustive when the whole surface is actually wanted.
"""

from dataclasses import dataclass, field
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks.outlier_workloads import (
    OutlierPlacement,
    OutlierSpec,
    WeightDistribution,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP


class ProfileName(str, Enum):
    SMOKE = "smoke"
    STANDARD = "standard"
    EXHAUSTIVE = "exhaustive"


def granularity_set(group_sizes):
    cases = [
        ("per_tensor", QuantizationConfig(granularity=PER_TENSOR)),
        ("per_channel", QuantizationConfig(granularity=PER_CHANNEL)),
    ]
    cases += [
        (
            f"group_{size}",
            QuantizationConfig(granularity=PER_GROUP, group_size=size),
        )
        for size in group_sizes
    ]
    return cases


@dataclass(frozen=True)
class BenchmarkProfile:
    """Everything one run should cover."""

    name: ProfileName

    precisions: tuple[PrecisionType, ...]
    granularities: tuple[tuple[str, QuantizationConfig], ...]

    synthetic_shapes: tuple[tuple[int, ...], ...]
    outlier_specs: tuple[OutlierSpec, ...]

    layer_selection: str
    source_dtype: torch.dtype

    warmup_iterations: int
    measured_iterations: int

    chunk_channels: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def case_estimate(self) -> int:
        return (
            len(self.precisions)
            * len(self.granularities)
            * max(1, len(self.synthetic_shapes))
        )


def smoke_profile() -> BenchmarkProfile:
    """Enough to prove the machinery runs; not enough to conclude anything."""

    return BenchmarkProfile(
        name=ProfileName.SMOKE,
        precisions=(PrecisionType.INT8, PrecisionType.INT4),
        granularities=tuple(granularity_set([64])),
        synthetic_shapes=((64, 128),),
        outlier_specs=(
            OutlierSpec(outlier_percentage=0.0),
            OutlierSpec(
                magnitude_multiplier=10.0,
                outlier_percentage=1.0,
            ),
        ),
        layer_selection="first",
        source_dtype=torch.float16,
        warmup_iterations=1,
        measured_iterations=3,
        chunk_channels=32,
    )


def standard_profile() -> BenchmarkProfile:
    """The comparison worth reading."""

    return BenchmarkProfile(
        name=ProfileName.STANDARD,
        precisions=(
            PrecisionType.INT8,
            PrecisionType.INT4,
            PrecisionType.UINT4,
            PrecisionType.NF4,
            PrecisionType.FP8_E4M3,
        ),
        granularities=tuple(granularity_set([64, 128])),
        synthetic_shapes=((1024, 1024),),
        outlier_specs=(
            OutlierSpec(outlier_percentage=0.0),
            OutlierSpec(magnitude_multiplier=10.0, outlier_percentage=0.1),
            OutlierSpec(magnitude_multiplier=10.0, outlier_percentage=1.0),
            OutlierSpec(magnitude_multiplier=100.0, outlier_percentage=1.0),
            OutlierSpec(
                distribution=WeightDistribution.HEAVY_TAILED,
                outlier_percentage=0.0,
            ),
        ),
        layer_selection="ends",
        source_dtype=torch.float16,
        warmup_iterations=3,
        measured_iterations=10,
        chunk_channels=128,
    )


def exhaustive_profile() -> BenchmarkProfile:
    """Every compatible configuration, including the outlier sweep."""

    multipliers = (2.0, 5.0, 10.0, 50.0, 100.0)
    percentages = (0.1, 1.0, 5.0)

    specs = [OutlierSpec(outlier_percentage=0.0)]

    specs += [
        OutlierSpec(
            magnitude_multiplier=multiplier,
            outlier_percentage=percentage,
            placement=placement,
        )
        for multiplier in multipliers
        for percentage in percentages
        for placement in (OutlierPlacement.RANDOM, OutlierPlacement.CHANNEL)
    ]

    specs += [
        OutlierSpec(distribution=distribution, outlier_percentage=0.0)
        for distribution in WeightDistribution
    ]

    return BenchmarkProfile(
        name=ProfileName.EXHAUSTIVE,
        precisions=(
            PrecisionType.INT8,
            PrecisionType.INT16,
            PrecisionType.INT4,
            PrecisionType.UINT8,
            PrecisionType.UINT4,
            PrecisionType.NF4,
            PrecisionType.FP4_E2M1,
            PrecisionType.FP8_E4M3,
        ),
        granularities=tuple(granularity_set([32, 64, 128, 256])),
        synthetic_shapes=((1024, 1024),),
        outlier_specs=tuple(specs),
        layer_selection="all",
        source_dtype=torch.float16,
        warmup_iterations=3,
        measured_iterations=10,
        chunk_channels=128,
    )


PROFILES = {
    ProfileName.SMOKE: smoke_profile,
    ProfileName.STANDARD: standard_profile,
    ProfileName.EXHAUSTIVE: exhaustive_profile,
}


def get_profile(name: str | ProfileName) -> BenchmarkProfile:

    try:
        key = ProfileName(name)
    except ValueError:
        raise ValueError(
            f"Unknown profile {name!r}; choose from "
            f"{[profile.value for profile in ProfileName]}"
        ) from None

    return PROFILES[key]()
