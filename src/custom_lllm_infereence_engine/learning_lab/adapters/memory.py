"""Memory: the four different things that word means, kept apart.

The engine already separates them and this module refuses to blur them,
because a lesson that added a payload estimate to a measured peak would be
teaching arithmetic on incompatible quantities.

* **Logical payload** — ``numel() x element_size()``, plus the scales and
  zero points. What a checkpoint costs to store or send. Exact arithmetic,
  allocates nothing. From ``MemoryMetrics``.
* **Theoretical model footprint** — parameter count times bits per weight.
  Also pure arithmetic: a 70-billion-parameter estimate allocates nothing and
  is not bounded by the tensor limits. From
  ``PrecisionManager.estimate_weight_memory``.
* **Runtime peak** — what a process or allocator actually held while the
  operation ran. A *measurement*, and on CPU and MPS a sampled lower bound
  rather than an exact high-water mark. From ``MemoryProfiler``.
* **Device reservation** — what a driver has set aside, which exceeds the
  live tensors.

Estimates and measurements are returned under different keys, each labelled
with which kind it is.
"""

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    MemoryMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.memory import (
    MemoryProfiler,
)

BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3

ESTIMATE = "estimate"
MEASUREMENT = "measurement"


def describe_metrics(quantized) -> dict:
    """The engine's payload accounting for one quantized tensor."""

    metrics = MemoryMetrics.from_quantized(quantized)

    return {
        "kind": ESTIMATE,
        "kind_note": (
            "Exact arithmetic over tensor sizes. Not a runtime measurement: "
            "nothing was observed to confirm the process held this much."
        ),
        "original_precision": metrics.original_precision,
        "quantized_precision": metrics.quantized_precision,
        "number_of_weights": metrics.number_of_weights,
        "original_memory_bytes": metrics.original_memory_bytes,
        "quantized_data_memory_bytes": metrics.quantized_data_memory_bytes,
        "scale_memory_bytes": metrics.scale_memory_bytes,
        "zero_point_memory_bytes": metrics.zero_point_memory_bytes,
        "additional_metadata_memory_bytes": (
            metrics.additional_metadata_memory_bytes
        ),
        "total_metadata_memory_bytes": metrics.total_metadata_memory_bytes,
        "total_quantized_memory_bytes": metrics.total_quantized_memory_bytes,
        "compression_ratio": numbers.number(
            metrics.compression_ratio
        ).as_dict(),
        "memory_reduction_percentage": numbers.number(
            metrics.memory_reduction_percentage
        ).as_dict(),
        "effective_bits_per_weight": numbers.number(
            metrics.effective_bits_per_weight
        ).as_dict(),
        "metadata_overhead_percentage": numbers.number(
            metrics.metadata_overhead_percentage
        ).as_dict(),
        "padding_elements": metrics.padding_elements,
        "number_of_groups": metrics.number_of_groups,
        "quantized_data_storage_bytes": metrics.quantized_data_storage_bytes,
        "shares_storage": metrics.shares_storage,
        "saves_memory": metrics.saves_memory,
        "metadata_cancels_the_saving": metrics.metadata_cancels_the_saving,
        "source": (
            "engine.quantization.analysis.MemoryMetrics.from_quantized"
        ),
    }


def analyse(weights: torch.Tensor, precision, config=None) -> dict:
    """Quantize and break the resulting payload down."""

    quantizer = QuantizerRegistry.get(precision, config)

    quantized = quantizer.quantize(weights)

    metrics = describe_metrics(quantized)

    breakdown = [
        {
            "component": "codes",
            "bytes": metrics["quantized_data_memory_bytes"],
            "note": "The payload proper: one code per weight, padding "
            "included.",
        },
        {
            "component": "scales",
            "bytes": metrics["scale_memory_bytes"],
            "note": f"{metrics['number_of_groups']} scale(s).",
        },
        {
            "component": "zero points",
            "bytes": metrics["zero_point_memory_bytes"],
            "note": (
                "One per group, for an asymmetric format."
                if metrics["zero_point_memory_bytes"]
                else "None: this format is symmetric."
            ),
        },
        {
            "component": "codebook",
            "bytes": metrics["additional_metadata_memory_bytes"],
            "note": (
                "A lookup table, held once per device."
                if metrics["additional_metadata_memory_bytes"]
                else "None: this format encodes arithmetically."
            ),
        },
    ]

    total = metrics["total_quantized_memory_bytes"]

    for item in breakdown:
        item["percentage"] = numbers.number(
            item["bytes"] / total * 100 if total else 0.0
        ).as_dict()

    return {
        "metrics": metrics,
        "breakdown": breakdown,
        "explanation": (
            f"{metrics['number_of_weights']} weights at "
            f"{metrics['effective_bits_per_weight']['value']:.3f} effective "
            f"bits each. The nominal width is "
            f"{PrecisionType(metrics['quantized_precision']).bits} bits; the "
            f"difference is the metadata and any padding, and it is why a "
            f"4-bit format does not give an 8x reduction."
        ),
    }


def estimate_model(
    parameter_count: int,
    precisions=None,
) -> dict:
    """Theoretical weight memory for a parameter count.

    Arithmetic on an integer, so a 70-billion-parameter estimate costs
    nothing and allocates nothing. Deliberately *not* bounded by the tensor
    limits: refusing to calculate a large model's footprint would make this
    useless, while refusing to allocate one is what keeps the machine
    responsive.
    """

    if not isinstance(parameter_count, int) or isinstance(
        parameter_count, bool
    ):
        raise ValueError("parameter_count must be an integer")

    if parameter_count < 0:
        raise ValueError("parameter_count cannot be negative")

    precisions = precisions or [
        PrecisionType.FP32,
        PrecisionType.FP16,
        PrecisionType.BF16,
        PrecisionType.FP8_E4M3,
        PrecisionType.INT8,
        PrecisionType.NF4,
        PrecisionType.INT4,
    ]

    rows = []

    baseline = PrecisionManager.estimate_weight_memory(
        parameter_count, PrecisionType.FP32
    )

    for precision in precisions:

        precision = PrecisionType(precision)

        total = PrecisionManager.estimate_weight_memory(
            parameter_count, precision
        )

        rows.append(
            {
                "precision": precision.value,
                "bits_per_weight": precision.bits,
                "bytes": total,
                "mebibytes": numbers.number(total / BYTES_PER_MIB).as_dict(),
                "gibibytes": numbers.number(total / BYTES_PER_GIB).as_dict(),
                "ratio_against_fp32": numbers.number(
                    baseline / total if total else 0.0
                ).as_dict(),
            }
        )

    return {
        "kind": ESTIMATE,
        "kind_note": (
            "Pure arithmetic: parameter count times bits, rounded up to "
            "whole bytes. No tensor was allocated and no memory was "
            "observed. This is the weights only — activations, the KV cache "
            "and the framework's own overhead are not included, and on a "
            "real model they are not small."
        ),
        "parameter_count": parameter_count,
        "rows": rows,
        "excludes": [
            "activation memory, which scales with batch and sequence length",
            "the KV cache, which scales with both and with layer count",
            "optimizer state, if training",
            "the metadata a quantized format carries, which this ignores "
            "because it depends on the granularity",
            "framework and driver overhead",
        ],
        "source": (
            "engine.model.precision.PrecisionManager.estimate_weight_memory"
        ),
    }


def profile_runtime(
    weights: torch.Tensor,
    precision,
    config=None,
) -> dict:
    """Measure what quantizing actually cost at runtime.

    Reuses ``MemoryProfiler``, so the sampled-versus-exact distinction is the
    engine's. ``peak_is_measured`` is False on CPU and MPS, which means the
    peak is a lower bound: a spike shorter than the 1 ms sampling interval is
    invisible.
    """

    quantizer = QuantizerRegistry.get(precision, config)

    probe = quantizer.quantize(weights)

    profiler = MemoryProfiler()

    profile, held = profiler.profile(
        lambda: quantizer.quantize(weights),
        device=weights.device,
        payload_bytes=probe.data_memory_bytes,
        metadata_bytes=probe.metadata_memory_bytes,
    )

    del held

    return {
        "kind": MEASUREMENT,
        "kind_note": (
            "Observed while the operation ran. "
            + (
                "Exact: this backend keeps its own high-water marks."
                if profile.peak_is_measured
                else "A sampled lower bound: this backend exposes no peak "
                "counter, so a background thread polled at "
                f"{profile.sample_interval_seconds * 1000:.0f} ms and any "
                "shorter spike was missed."
            )
        ),
        "backend": profile.backend.value,
        "methodology": profile.methodology,
        "peak_is_measured": profile.peak_is_measured,
        "sample_count": profile.sample_count,
        "baseline_bytes": profile.baseline_bytes,
        "final_bytes": profile.final_bytes,
        "peak_bytes": profile.peak_bytes,
        "peak_increase_bytes": profile.peak_increase_bytes,
        "retained_bytes": profile.retained_bytes,
        "payload_bytes": profile.payload_bytes,
        "metadata_bytes": profile.metadata_bytes,
        "estimated_temporary_bytes": profile.estimated_temporary_bytes,
        "temporary_note": (
            "Withheld on the CPU backend: process RSS is swamped by "
            "interpreter and library activity, so the remainder would not be "
            "attributable to the operation."
            if profile.estimated_temporary_bytes is None
            else "Peak above baseline that the stored payload does not "
            "explain — the grouped copy and the intermediate tensors."
        ),
        "peak_against_payload": numbers.number(
            profile.peak_increase_bytes / profile.payload_bytes
            if profile.payload_bytes
            else 0.0
        ).as_dict(),
        "warnings": [
            "Backend figures are not addends. On Apple Silicon unified "
            "memory, process RSS and MPS driver memory overlap, so adding "
            "them double-counts — and RSS is not known to contain all driver "
            "allocations either, so neither direction of inference is safe.",
            "The caching allocator keeps freed blocks, so a peak often "
            "reflects an earlier allocation. Independent cases need a reset "
            "between them.",
        ],
        "source": (
            "performance_toolkit.instrumentation.memory.MemoryProfiler"
        ),
    }


def estimate_against_measurement(
    weights: torch.Tensor,
    precision,
    config=None,
) -> dict:
    """Put the payload estimate next to the runtime measurement.

    They are different quantities and the ratio between them is the point:
    the estimate says what the result costs to keep, the measurement says
    what it cost to produce, and on MPS the second can be tens of times the
    first.
    """

    estimated = analyse(weights, precision, config)

    measured = profile_runtime(weights, precision, config)

    return {
        "estimate": estimated,
        "measurement": measured,
        "comparison": {
            "payload_bytes": estimated["metrics"][
                "total_quantized_memory_bytes"
            ],
            "peak_increase_bytes": measured["peak_increase_bytes"],
            "peak_is_measured": measured["peak_is_measured"],
            "explanation": (
                "The estimate is what the payload occupies once it exists. "
                "The measurement includes everything the encoder needed "
                "while producing it — the grouped copy, the bucketize "
                "result, the comparison tensors — which is transient but "
                "real, and which is what decides whether a large weight "
                "matrix can be quantized at all. Chunked quantization exists "
                "to cap it."
            ),
        },
    }
