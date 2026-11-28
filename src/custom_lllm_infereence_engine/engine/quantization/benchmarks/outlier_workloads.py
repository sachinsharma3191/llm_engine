"""Reproducible weight tensors with controlled outliers.

Quantization error is dominated by the largest magnitude in whatever region
shares a scale, so the interesting question is not "how much error" but "how
much error does one large weight impose on its neighbours". These workloads
make that controllable: a base distribution, a chosen fraction of elements,
a magnitude multiplier, and a placement rule.

Every workload is built from an explicit seed, so the same spec produces the
same tensor on every call and every quantization configuration is compared
against identical weights.

A caution on reading the results: relative L2 error does **not** have to rise
with outlier magnitude. A single enormous weight dominates the norm it is
divided by, so the relative figure can fall while the ordinary weights are
reconstructed far worse. The split between outlier and non-outlier error
exists to show that, and the benchmark reports both.
"""

from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis import (
    ErrorMetrics,
)

DEFAULT_SEED = 42

# Degrees of freedom for the heavy-tailed draw. Three keeps a finite variance
# while producing far more extreme values than a normal.
STUDENT_T_DEGREES_OF_FREEDOM = 3

REPORTED_PERCENTILES = (0.1, 1.0, 25.0, 50.0, 75.0, 99.0, 99.9)


class WeightDistribution(str, Enum):
    """The shape of the weights before outliers are introduced."""

    NORMAL = "normal"
    UNIFORM = "uniform"
    HEAVY_TAILED = "heavy_tailed"


class OutlierPlacement(str, Enum):
    """Where the amplified elements sit."""

    # Scattered uniformly, the usual assumption.
    RANDOM = "random"

    # Whole channels amplified, which is what activation outliers look like
    # in practice and what per-channel scaling is meant to absorb.
    CHANNEL = "channel"

    # Clustered at the start, so one group carries all of them.
    CLUSTERED = "clustered"


@dataclass(frozen=True)
class OutlierSpec:
    """A reproducible description of one workload."""

    distribution: WeightDistribution = WeightDistribution.NORMAL
    magnitude_multiplier: float = 1.0
    outlier_percentage: float = 0.0
    placement: OutlierPlacement = OutlierPlacement.RANDOM
    seed: int = DEFAULT_SEED

    def __post_init__(self):

        object.__setattr__(
            self, "distribution", WeightDistribution(self.distribution)
        )
        object.__setattr__(
            self, "placement", OutlierPlacement(self.placement)
        )

        if self.magnitude_multiplier <= 0:
            raise ValueError("magnitude_multiplier must be positive")

        if not 0.0 <= self.outlier_percentage <= 100.0:
            raise ValueError("outlier_percentage must be between 0 and 100")

    @property
    def label(self) -> str:
        return (
            f"{self.distribution.value}"
            f"/x{self.magnitude_multiplier:g}"
            f"/{self.outlier_percentage:g}%"
            f"/{self.placement.value}"
        )

    @property
    def has_outliers(self) -> bool:
        return self.outlier_percentage > 0 and self.magnitude_multiplier != 1.0


@dataclass(frozen=True)
class OutlierWorkload:
    """Weights plus the mask saying which elements were amplified."""

    weights: torch.Tensor
    outlier_mask: torch.Tensor
    spec: OutlierSpec

    @property
    def outlier_count(self) -> int:
        return int(self.outlier_mask.sum().item())

    @property
    def non_outlier_count(self) -> int:
        return self.weights.numel() - self.outlier_count

    def percentiles(self) -> dict[str, float]:
        """Magnitude distribution, for reading alongside the error."""

        flat = self.weights.detach().float().reshape(-1)

        quantiles = torch.tensor(
            [rank / 100 for rank in REPORTED_PERCENTILES],
            device=flat.device,
        )

        values = torch.quantile(flat, quantiles)

        return {
            f"p{rank:g}": value.item()
            for rank, value in zip(REPORTED_PERCENTILES, values)
        }

    def statistics(self) -> dict[str, float]:
        flat = self.weights.detach().float().reshape(-1)

        return {
            "minimum": flat.min().item(),
            "maximum": flat.max().item(),
            "mean": flat.mean().item(),
            "standard_deviation": (
                flat.std().item() if flat.numel() > 1 else 0.0
            ),
            "absolute_maximum": flat.abs().max().item(),
        }


def build_workload(
    spec: OutlierSpec,
    shape: tuple[int, ...],
    device: torch.device | None = None,
) -> OutlierWorkload:
    """Create the tensor this spec describes.

    Built on the CPU from a seeded generator and then moved, so the values do
    not depend on which backend is being benchmarked.
    """

    generator = torch.Generator().manual_seed(spec.seed)

    weights = _base_distribution(spec.distribution, shape, generator)

    mask = _outlier_mask(spec, shape, generator)

    if spec.magnitude_multiplier != 1.0 and mask.any():
        weights = torch.where(
            mask, weights * spec.magnitude_multiplier, weights
        )

    if device is not None:
        weights = weights.to(device)
        mask = mask.to(device)

    return OutlierWorkload(weights=weights, outlier_mask=mask, spec=spec)


def _base_distribution(distribution, shape, generator) -> torch.Tensor:

    if distribution is WeightDistribution.NORMAL:
        return torch.randn(shape, generator=generator)

    if distribution is WeightDistribution.UNIFORM:
        # Centred on zero so symmetric formats are not handed a free offset.
        return torch.rand(shape, generator=generator) * 2 - 1

    # Student's t: a normal divided by the root of a scaled chi-square.
    normal = torch.randn(shape, generator=generator)

    chi_square = sum(
        torch.randn(shape, generator=generator).square()
        for _ in range(STUDENT_T_DEGREES_OF_FREEDOM)
    )

    return normal / (chi_square / STUDENT_T_DEGREES_OF_FREEDOM).sqrt()


def _outlier_mask(spec, shape, generator) -> torch.Tensor:

    mask = torch.zeros(shape, dtype=torch.bool)

    if spec.outlier_percentage <= 0:
        return mask

    total = mask.numel()

    count = max(1, round(total * spec.outlier_percentage / 100))

    flat = mask.reshape(-1)

    if spec.placement is OutlierPlacement.RANDOM:
        chosen = torch.randperm(total, generator=generator)[:count]
        flat[chosen] = True

    elif spec.placement is OutlierPlacement.CLUSTERED:
        flat[:count] = True

    else:
        # Whole channels, so a per-channel scale can absorb them entirely.
        if mask.ndim < 2:
            flat[:count] = True
        else:
            channels = mask.shape[0]
            per_channel = mask.numel() // channels
            channel_count = max(1, min(channels, round(count / per_channel)))

            chosen = torch.randperm(channels, generator=generator)[
                :channel_count
            ]
            mask[chosen] = True

    return mask


@dataclass(frozen=True)
class OutlierErrorBreakdown:
    """Reconstruction error split by whether an element was amplified."""

    overall: ErrorMetrics
    outlier: ErrorMetrics | None
    non_outlier: ErrorMetrics | None

    original_zero_percentage: float
    reconstructed_zero_percentage: float
    nonzero_collapsed_to_zero: int

    @property
    def collapse_percentage(self) -> float:
        """Share of originally nonzero weights reconstructed as exactly zero.

        The failure mode that matters most: a weight that quantizes to the
        zero code contributes nothing at all downstream.
        """

        nonzero = 100.0 - self.original_zero_percentage

        if nonzero <= 0:
            return 0.0

        return self.nonzero_collapsed_to_zero / self.overall.number_of_elements * 100

    def as_dict(self) -> dict:
        return {
            "mae": self.overall.mean_absolute_error,
            "max_error": self.overall.max_absolute_error,
            "rmse": self.overall.root_mean_squared_error,
            "relative_l2_percentage": self.overall.relative_l2_error_percentage,
            "cosine_similarity": self.overall.cosine_similarity,
            "outlier_mae": (
                self.outlier.mean_absolute_error if self.outlier else None
            ),
            "outlier_relative_l2_percentage": (
                self.outlier.relative_l2_error_percentage
                if self.outlier
                else None
            ),
            "non_outlier_mae": (
                self.non_outlier.mean_absolute_error
                if self.non_outlier
                else None
            ),
            "non_outlier_relative_l2_percentage": (
                self.non_outlier.relative_l2_error_percentage
                if self.non_outlier
                else None
            ),
            "original_zero_percentage": self.original_zero_percentage,
            "reconstructed_zero_percentage": self.reconstructed_zero_percentage,
            "nonzero_collapsed_to_zero": self.nonzero_collapsed_to_zero,
            "collapse_percentage": self.collapse_percentage,
        }


@torch.no_grad()
def analyse_outliers(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    outlier_mask: torch.Tensor,
) -> OutlierErrorBreakdown:
    """Split the reconstruction error by outlier membership.

    Reuses the shared ErrorMetrics on each subset, so the overall figures and
    the two partial ones come from identical formulas.
    """

    overall = ErrorMetrics.compute(original, reconstructed)

    flat_original = original.reshape(-1)
    flat_reconstructed = reconstructed.reshape(-1)
    flat_mask = outlier_mask.reshape(-1)

    outlier = (
        ErrorMetrics.compute(
            flat_original[flat_mask], flat_reconstructed[flat_mask]
        )
        if bool(flat_mask.any())
        else None
    )

    non_outlier = (
        ErrorMetrics.compute(
            flat_original[~flat_mask], flat_reconstructed[~flat_mask]
        )
        if bool((~flat_mask).any())
        else None
    )

    original_zero = flat_original == 0
    reconstructed_zero = flat_reconstructed.float() == 0

    total = flat_original.numel()

    collapsed = int((reconstructed_zero & ~original_zero).sum().item())

    return OutlierErrorBreakdown(
        overall=overall,
        outlier=outlier,
        non_outlier=non_outlier,
        original_zero_percentage=original_zero.sum().item() / total * 100,
        reconstructed_zero_percentage=(
            reconstructed_zero.sum().item() / total * 100
        ),
        nonzero_collapsed_to_zero=collapsed,
    )
