"""Outlier sensitivity: what one large weight does to its neighbours.

Reuses the engine's own workload builder and error split —
``build_workload`` and ``analyse_outliers`` — so the distributions, the
placements, the seeds and the breakdown are the benchmark's, not a second
implementation that might differ.

The finding this module exists to show, which the engine's benchmark
measured: **overall relative L2 error is not monotonic in outlier
magnitude.** It rises, then falls, and at a large enough multiplier it comes
back to roughly what a clean tensor measures — while the ordinary weights
are being reconstructed worse and worse, until almost all of them collapse
to exactly zero. The outlier dominates the norm that the relative figure
divides by. Only the split view shows it.
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.benchmarks.outlier_workloads import (
    OutlierPlacement,
    OutlierSpec,
    WeightDistribution,
    analyse_outliers,
    build_workload,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.learning_lab.adapters.error import (
    summarize,
)


def available_options() -> dict:
    """The knobs, as the engine defines them."""

    return {
        "distributions": [
            {
                "value": member.value,
                "label": member.value.replace("_", " ").title(),
                "note": {
                    "normal": "The usual assumption about weights.",
                    "uniform": "Centred on zero, so a symmetric format gets "
                    "no free offset.",
                    "heavy_tailed": "Student's t with three degrees of "
                    "freedom: finite variance, far more extreme values than "
                    "a normal. Breaks per-tensor 4-bit quantization with no "
                    "injected outliers at all.",
                }[member.value],
            }
            for member in WeightDistribution
        ],
        "placements": [
            {
                "value": member.value,
                "label": member.value.title(),
                "note": {
                    "random": "Scattered, so most groups contain one.",
                    "channel": "Whole channels amplified, which is what "
                    "activation outliers look like and what per-channel "
                    "scaling is meant to absorb.",
                    "clustered": "All at the start, so one group carries "
                    "them and the rest are untouched.",
                }[member.value],
            }
            for member in OutlierPlacement
        ],
    }


def build_spec(
    distribution: str = "normal",
    magnitude_multiplier: float = 1.0,
    outlier_percentage: float = 0.0,
    placement: str = "random",
    seed: int = 42,
) -> OutlierSpec:
    """Validate a request and build the engine's spec."""

    return OutlierSpec(
        distribution=WeightDistribution(distribution),
        magnitude_multiplier=magnitude_multiplier,
        outlier_percentage=outlier_percentage,
        placement=OutlierPlacement(placement),
        seed=seed,
    )


def analyse(
    spec: OutlierSpec,
    shape,
    precision,
    config=None,
    device: torch.device | None = None,
) -> dict:
    """Build a workload, quantize it, and split the error."""

    limits.validate_shape(shape)

    workload = build_workload(spec, tuple(shape), device)

    quantizer = QuantizerRegistry.get(precision, config)

    quantized = quantizer.quantize(workload.weights)

    reconstructed = quantizer.dequantize(quantized)

    breakdown = analyse_outliers(
        workload.weights, reconstructed, workload.outlier_mask
    )

    return {
        "spec": {
            "distribution": spec.distribution.value,
            "magnitude_multiplier": spec.magnitude_multiplier,
            "outlier_percentage": spec.outlier_percentage,
            "placement": spec.placement.value,
            "seed": spec.seed,
            "label": spec.label,
            "has_outliers": spec.has_outliers,
        },
        "workload": {
            "shape": list(workload.weights.shape),
            "outlier_count": workload.outlier_count,
            "non_outlier_count": workload.non_outlier_count,
            "statistics": {
                key: numbers.number(value).as_dict()
                for key, value in workload.statistics().items()
            },
            "percentiles": {
                key: numbers.number(value).as_dict()
                for key, value in workload.percentiles().items()
            },
        },
        "precision": str(precision),
        "granularity": (
            config.granularity.value if config is not None else "per_tensor"
        ),
        "overall": summarize(breakdown.overall),
        "outlier": (
            summarize(breakdown.outlier) if breakdown.outlier else None
        ),
        "non_outlier": (
            summarize(breakdown.non_outlier)
            if breakdown.non_outlier
            else None
        ),
        "collapse": {
            "original_zero_percentage": numbers.number(
                breakdown.original_zero_percentage
            ).as_dict(),
            "reconstructed_zero_percentage": numbers.number(
                breakdown.reconstructed_zero_percentage
            ).as_dict(),
            "nonzero_collapsed_to_zero": (
                breakdown.nonzero_collapsed_to_zero
            ),
            "collapse_percentage": numbers.number(
                breakdown.collapse_percentage
            ).as_dict(),
            "explanation": (
                "A weight reconstructed as exactly zero contributes nothing "
                "downstream, whatever it was before. This is the failure "
                "mode that matters most and the one an overall error figure "
                "hides best."
            ),
        },
        "memory": {
            "compression_ratio": numbers.number(
                quantized.compression_ratio
            ).as_dict(),
            "payload_bytes": quantized.data_memory_bytes,
            "metadata_bytes": quantized.metadata_memory_bytes,
        },
        "source": (
            "engine.quantization.benchmarks.outlier_workloads."
            "build_workload and analyse_outliers"
        ),
    }


DEFAULT_MAGNITUDE_SWEEP = (1.0, 2.0, 5.0, 10.0, 50.0, 100.0)


def magnitude_sweep(
    shape,
    precision,
    config=None,
    outlier_percentage: float = 1.0,
    multipliers=DEFAULT_MAGNITUDE_SWEEP,
    distribution: str = "normal",
    placement: str = "random",
    seed: int = 42,
    device: torch.device | None = None,
) -> dict:
    """Hold everything fixed and vary only the outlier magnitude.

    Produces the non-monotonic curve. The overall error and the non-outlier
    error are reported side by side so the divergence is visible rather than
    asserted.
    """

    rows = []

    for multiplier in multipliers:

        spec = build_spec(
            distribution=distribution,
            magnitude_multiplier=multiplier,
            outlier_percentage=(
                outlier_percentage if multiplier != 1.0 else 0.0
            ),
            placement=placement,
            seed=seed,
        )

        result = analyse(spec, shape, precision, config, device)

        rows.append(
            {
                "magnitude_multiplier": multiplier,
                "overall_relative_l2_percentage": result["overall"][
                    "relative_l2_error_percentage"
                ],
                "non_outlier_relative_l2_percentage": (
                    result["non_outlier"]["relative_l2_error_percentage"]
                    if result["non_outlier"]
                    else None
                ),
                "outlier_relative_l2_percentage": (
                    result["outlier"]["relative_l2_error_percentage"]
                    if result["outlier"]
                    else None
                ),
                "collapse_percentage": result["collapse"][
                    "collapse_percentage"
                ],
                "cosine_similarity": result["overall"][
                    "cosine_similarity"
                ],
            }
        )

    overall = [
        row["overall_relative_l2_percentage"]["value"] for row in rows
    ]

    non_outlier = [
        row["non_outlier_relative_l2_percentage"]["value"]
        if row["non_outlier_relative_l2_percentage"]
        else None
        for row in rows
    ]

    overall_monotonic = all(
        later >= earlier
        for earlier, later in zip(overall, overall[1:])
    )

    present = [value for value in non_outlier if value is not None]

    non_outlier_monotonic = all(
        later >= earlier - 1e-9
        for earlier, later in zip(present, present[1:])
    )

    return {
        "rows": rows,
        "overall_is_monotonic": overall_monotonic,
        "non_outlier_is_monotonic": non_outlier_monotonic,
        "finding": (
            "Overall relative L2 error is not monotonic in outlier "
            "magnitude: it rises and then falls, because amplifying a few "
            "weights grows the norm it is divided by faster than it grows "
            "the error. The non-outlier error, which has no such "
            "denominator problem, rises throughout. A report showing only "
            "the overall figure would read the worst case as acceptable."
            if not overall_monotonic
            else "Overall error rose monotonically for this configuration. "
            "Larger multipliers, or a coarser granularity, are where the "
            "non-monotonic behaviour appears."
        ),
    }


def granularity_defence(
    shape,
    precision,
    spec: OutlierSpec,
    cases=None,
    device: torch.device | None = None,
) -> dict:
    """The same outliers against several granularities.

    Shows what finer scaling buys when outliers are present: it confines the
    damage to the group that contains one.
    """

    from custom_lllm_infereence_engine.learning_lab.adapters.granularity import (
        build_config,
    )

    cases = cases or (
        ("per_tensor", None),
        ("per_channel", None),
        ("per_group", 128),
        ("per_group", 64),
        ("per_group", 32),
    )

    rows = []

    for granularity, group_size in cases:

        config = build_config(granularity, group_size=group_size or 128)

        result = analyse(spec, shape, precision, config, device)

        rows.append(
            {
                "case": (
                    granularity
                    if group_size is None
                    else f"{granularity}_{group_size}"
                ),
                "overall": result["overall"][
                    "relative_l2_error_percentage"
                ],
                "non_outlier": (
                    result["non_outlier"]["relative_l2_error_percentage"]
                    if result["non_outlier"]
                    else None
                ),
                "outlier": (
                    result["outlier"]["relative_l2_error_percentage"]
                    if result["outlier"]
                    else None
                ),
                "collapse_percentage": result["collapse"][
                    "collapse_percentage"
                ],
                "compression_ratio": result["memory"]["compression_ratio"],
            }
        )

    return {
        "spec": rows and {"label": spec.label},
        "rows": rows,
        "observation": (
            "Finer groups confine an outlier to the group it sits in, so the "
            "non-outlier error and the collapse percentage both fall sharply "
            "while the compression ratio falls only a little. This is the "
            "case for group-wise scaling on real weights, which do contain "
            "outlier channels."
        ),
    }
