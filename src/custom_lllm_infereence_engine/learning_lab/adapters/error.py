"""Quantization error metrics, each explained by what it refuses to hide.

Every number here comes from ``engine.quantization.analysis.ErrorMetrics``.
Nothing is recomputed: the engine already centralized these formulas
precisely so there would be one implementation, and a second one here would
undo that.

What this adds is the reason to look at more than one of them. The six
metrics disagree, and the disagreements are informative:

* MAE is the typical error. It is insensitive to a few large ones.
* Maximum absolute error is the worst case, and says nothing about the rest.
* MSE and RMSE punish large errors quadratically, so they sit between the
  two and move when outliers appear.
* Relative L2 normalizes by the signal, which makes it comparable across
  tensors — and makes it *non-monotonic* in outlier magnitude, because the
  norm it divides by grows too.
* Cosine similarity ignores magnitude entirely and asks only whether the
  reconstruction points the same way.

A report that showed one of these could call a catastrophe acceptable, which
is what the outlier module demonstrates.
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis import (
    ErrorMetrics,
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers

METRICS = (
    {
        "key": "mean_absolute_error",
        "label": "Mean absolute error (MAE)",
        "formula": r"\mathrm{MAE} = \frac{1}{n}\sum_i |w_i - \hat{w}_i|",
        "units": "same as the weights",
        "reads": "the typical error",
        "blind_to": (
            "a small number of very large errors, which it averages away"
        ),
    },
    {
        "key": "max_absolute_error",
        "label": "Maximum absolute error",
        "formula": r"\max_i |w_i - \hat{w}_i|",
        "units": "same as the weights",
        "reads": "the worst single weight",
        "blind_to": "how many weights are near that worst case",
    },
    {
        "key": "mean_squared_error",
        "label": "Mean squared error (MSE)",
        "formula": r"\mathrm{MSE} = \frac{1}{n}\sum_i (w_i - \hat{w}_i)^2",
        "units": "the square of the weights' units",
        "reads": "error with large deviations weighted quadratically",
        "blind_to": "nothing in particular; its units are hard to interpret",
    },
    {
        "key": "root_mean_squared_error",
        "label": "Root mean squared error (RMSE)",
        "formula": r"\mathrm{RMSE} = \sqrt{\mathrm{MSE}}",
        "units": "same as the weights",
        "reads": "MSE back in the weights' own units",
        "blind_to": "the distinction between many small and few large errors",
    },
    {
        "key": "relative_l2_error",
        "label": "Relative L2 error",
        "formula": (
            r"\frac{\lVert w - \hat{w} \rVert_2}{\lVert w \rVert_2}"
        ),
        "units": "dimensionless",
        "reads": "error as a fraction of the signal, comparable across "
        "tensors",
        "blind_to": (
            "its own denominator: amplifying a few weights raises the norm "
            "faster than the error, so this can fall while the ordinary "
            "weights are reconstructed worse"
        ),
    },
    {
        "key": "cosine_similarity",
        "label": "Cosine similarity",
        "formula": (
            r"\frac{w \cdot \hat{w}}"
            r"{\lVert w \rVert_2 \lVert \hat{w} \rVert_2}"
        ),
        "units": "dimensionless, in [-1, 1]",
        "reads": "whether the reconstruction points the same direction",
        "blind_to": (
            "magnitude entirely: a reconstruction scaled by one half has "
            "cosine similarity 1"
        ),
    },
)


def available_metrics() -> list[dict]:
    return [dict(metric) for metric in METRICS]


def summarize(metrics: ErrorMetrics) -> dict:
    """Wrap the engine's metrics for transport, preserving its edge cases.

    ``cosine_similarity`` is None when either vector has zero magnitude,
    which is a different statement from zero similarity and is kept as None.
    ``relative_l2_error`` is infinity when the original is zero and the
    reconstruction is not, which JSON cannot carry as a number and which the
    wrapper tags instead.
    """

    return {
        "mean_absolute_error": numbers.number(
            metrics.mean_absolute_error
        ).as_dict(),
        "max_absolute_error": numbers.number(
            metrics.max_absolute_error
        ).as_dict(),
        "mean_squared_error": numbers.number(
            metrics.mean_squared_error
        ).as_dict(),
        "root_mean_squared_error": numbers.number(
            metrics.root_mean_squared_error
        ).as_dict(),
        "relative_l2_error": numbers.number(
            metrics.relative_l2_error
        ).as_dict(),
        "relative_l2_error_percentage": numbers.number(
            metrics.relative_l2_error_percentage
        ).as_dict(),
        "cosine_similarity": numbers.optional(metrics.cosine_similarity),
        "cosine_similarity_is_defined": metrics.cosine_similarity_is_defined,
        "number_of_elements": metrics.number_of_elements,
        "is_exact": metrics.is_exact,
        "source": "engine.quantization.analysis.ErrorMetrics.compute",
    }


def compute(original: torch.Tensor, reconstructed: torch.Tensor) -> dict:
    """Metrics for an explicit pair of tensors."""

    metrics = ErrorMetrics.compute(original, reconstructed)

    return summarize(metrics)


def analyse_round_trip(weights: torch.Tensor, precision, config=None) -> dict:
    """Quantize, reconstruct, and report both error and memory."""

    quantizer = QuantizerRegistry.get(precision, config)

    report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

    return {
        "precision": report.quantization_precision,
        "granularity": report.quantization_granularity,
        "group_size": report.group_size,
        "shape": list(report.original_shape),
        "dtype": str(report.original_dtype),
        "device": str(report.device),
        "number_of_weights": report.number_of_weights,
        "error": summarize(report.error),
        "memory": _memory(report.memory),
        "summary": report.summary(),
    }


def _memory(memory) -> dict | None:

    if memory is None:
        return None

    return {
        "original_memory_bytes": memory.original_memory_bytes,
        "quantized_data_memory_bytes": memory.quantized_data_memory_bytes,
        "total_metadata_memory_bytes": memory.total_metadata_memory_bytes,
        "total_quantized_memory_bytes": memory.total_quantized_memory_bytes,
        "compression_ratio": numbers.number(
            memory.compression_ratio
        ).as_dict(),
        "effective_bits_per_weight": numbers.number(
            memory.effective_bits_per_weight
        ).as_dict(),
        "metadata_overhead_percentage": numbers.number(
            memory.metadata_overhead_percentage
        ).as_dict(),
        "padding_elements": memory.padding_elements,
        "number_of_groups": memory.number_of_groups,
    }


def per_element(
    weights: torch.Tensor,
    precision,
    config=None,
) -> dict:
    """Every weight's own error, so the aggregates can be checked by eye."""

    limits.validate_detail_request(weights.numel())

    quantizer = QuantizerRegistry.get(precision, config)

    quantized = quantizer.quantize(weights)
    reconstructed = quantizer.dequantize(quantized)

    original_flat = weights.detach().float().reshape(-1)
    back_flat = reconstructed.detach().float().reshape(-1)

    error = (original_flat - back_flat).abs()

    metrics = ErrorMetrics.compute(weights, reconstructed)

    return {
        "rows": [
            {
                "index": index,
                "original": numbers.number(original_flat[index]).as_dict(),
                "reconstructed": numbers.number(back_flat[index]).as_dict(),
                "error": numbers.number(error[index]).as_dict(),
                "squared_error": numbers.number(
                    error[index] ** 2
                ).as_dict(),
                "collapsed_to_zero": bool(
                    (back_flat[index] == 0).item()
                    and (original_flat[index] != 0).item()
                ),
            }
            for index in range(original_flat.numel())
        ],
        "aggregates": summarize(metrics),
        "hand_check": {
            "sum_of_absolute_errors": numbers.number(error.sum()).as_dict(),
            "count": error.numel(),
            "mae_by_hand": numbers.number(
                error.sum() / error.numel()
            ).as_dict(),
            "note": (
                "The sum over the count reproduces MAE, which is the point: "
                "the aggregate is not a black box."
            ),
        },
    }


def compare_formats(
    weights: torch.Tensor,
    precisions,
    config=None,
) -> dict:
    """One tensor through several formats, ranked by each metric.

    The rankings can disagree, which is the lesson: a format that wins on
    cosine similarity can lose on maximum error.
    """

    if not precisions:
        raise ValueError("Comparing needs at least one format")

    rows = []

    for precision in precisions:

        quantizer = QuantizerRegistry.get(precision, config)

        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        rows.append(
            {
                "precision": report.quantization_precision,
                "error": summarize(report.error),
                "memory": _memory(report.memory),
            }
        )

    rankings = {}

    for metric in (
        "mean_absolute_error",
        "max_absolute_error",
        "root_mean_squared_error",
        "relative_l2_error_percentage",
    ):
        rankings[metric] = [
            row["precision"]
            for row in sorted(
                rows,
                key=lambda row: (
                    row["error"][metric]["value"]
                    if row["error"][metric]["value"] is not None
                    else float("inf")
                ),
            )
        ]

    rankings["cosine_similarity"] = [
        row["precision"]
        for row in sorted(
            rows,
            key=lambda row: -(
                row["error"]["cosine_similarity"]["value"]
                if row["error"]["cosine_similarity"] is not None
                and row["error"]["cosine_similarity"]["value"] is not None
                else -1.0
            ),
        )
    ]

    distinct = {tuple(order) for order in rankings.values()}

    return {
        "rows": rows,
        "rankings": rankings,
        "rankings_agree": len(distinct) == 1,
        "note": (
            "Every metric ranks these formats the same way here."
            if len(distinct) == 1
            else "The metrics disagree about the ordering, which is why more "
            "than one is reported."
        ),
    }


def edge_cases() -> list[dict]:
    """The cases where a metric is undefined, and what the engine returns.

    Worth a lesson of its own: these are the situations where a naive
    implementation returns a plausible wrong number instead of admitting it
    has none.
    """

    cases = []

    zero = torch.zeros(4)
    nonzero = torch.ones(4)

    for label, original, reconstructed, note in (
        (
            "both zero",
            zero,
            zero.clone(),
            "No error and no signal. Relative L2 is defined as 0, not NaN: "
            "a perfect reconstruction of nothing is still perfect.",
        ),
        (
            "original zero, reconstruction not",
            zero,
            nonzero,
            "The denominator is zero and the numerator is not, so relative "
            "L2 is genuinely infinite. Reported as infinity rather than "
            "clamped to a large number.",
        ),
        (
            "reconstruction zero",
            nonzero,
            zero,
            "Cosine similarity is undefined because one vector has no "
            "direction. Reported as None, which is not the same as 0.",
        ),
        (
            "exact reconstruction",
            nonzero,
            nonzero.clone(),
            "Every metric at its best. is_exact distinguishes this from "
            "merely small error.",
        ),
    ):

        metrics = ErrorMetrics.compute(original, reconstructed)

        cases.append(
            {
                "case": label,
                "original": numbers.tensor_values(original),
                "reconstructed": numbers.tensor_values(reconstructed),
                "metrics": summarize(metrics),
                "note": note,
            }
        )

    return cases
