"""Latency and throughput, with cold start kept separate from steady state.

Reuses ``LatencyProfiler`` and ``MemoryProfiler`` entirely. There is no
second benchmarking framework here: the profiler already handles warmup,
device synchronization, nearest-rank percentiles and the separately timed
first call, and reimplementing any of that would produce numbers that
disagree with the engine's own benchmarks.

What this module adds is the framing a lesson needs:

* **Cold start is a different measurement.** On MPS the first call can be
  tens of times the steady-state median, because of kernel compilation and
  lazy allocation. Averaging it in would make every number wrong.
* **Nothing here measures inference.** These are conversion kernels over a
  weight tensor. A faster encode does not make a model faster, and no format
  in the engine is executed in.
* **Throughput is a defined quantity, not a hardware figure.** It is the
  payload bytes the caller declared divided by the median elapsed time, and
  must not be compared against a device's specified bandwidth.
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    LatencyProfiler,
    percentile,
    seed_everything,
)

DEFAULT_WARMUP = 3
DEFAULT_ITERATIONS = 10


def summarize(statistics) -> dict:
    """Wrap the engine's latency statistics, with the caveats attached."""

    return {
        "operation": statistics.operation,
        "device": statistics.device,
        "iterations": statistics.iterations,
        "warmup_iterations": statistics.warmup_iterations,
        "cold_start_ms": numbers.number(statistics.cold_start_ms).as_dict(),
        "cold_start_overhead_ms": numbers.number(
            statistics.cold_start_overhead_ms
        ).as_dict(),
        "minimum_ms": numbers.number(statistics.minimum_ms).as_dict(),
        "median_ms": numbers.number(statistics.median_ms).as_dict(),
        "maximum_ms": numbers.number(statistics.maximum_ms).as_dict(),
        "mean_ms": numbers.number(statistics.mean_ms).as_dict(),
        "standard_deviation_ms": numbers.number(
            statistics.standard_deviation_ms
        ).as_dict(),
        "p50_ms": numbers.number(statistics.p50_ms).as_dict(),
        "p90_ms": numbers.number(statistics.p90_ms).as_dict(),
        "p95_ms": numbers.number(statistics.p95_ms).as_dict(),
        "p99_ms": numbers.number(statistics.p99_ms).as_dict(),
        "is_steady": statistics.is_steady,
        "items": statistics.items,
        "payload_bytes": statistics.payload_bytes,
        "items_per_second": numbers.optional(statistics.items_per_second),
        "payload_bytes_per_second": numbers.optional(
            statistics.effective_bandwidth_bytes_per_second
        ),
        "samples_ms": [
            numbers.number(sample).as_dict()
            for sample in statistics.samples_ms
        ],
        "notes": [
            "Percentiles are nearest-rank with no interpolation, so every "
            "value reported was observed. At "
            f"{statistics.iterations} iterations, P95 and P99 may return the "
            "same sample.",
            "Cold start is the first call, timed before any warmup. It is "
            "reported separately rather than averaged in.",
            "payload_bytes_per_second is the declared payload over the "
            "median time. It is not physical memory bandwidth and must not "
            "be compared against a device's specification.",
        ],
        "source": (
            "performance_toolkit.instrumentation.latency.LatencyProfiler"
        ),
    }


def profile_quantization(
    weights: torch.Tensor,
    precision,
    config=None,
    warmup_iterations: int = DEFAULT_WARMUP,
    iterations: int = DEFAULT_ITERATIONS,
    seed: int = 42,
) -> dict:
    """Time quantize and dequantize separately, on the weights' device."""

    limits.validate_iterations(iterations, warmup_iterations)

    seed_everything(seed)

    quantizer = QuantizerRegistry.get(precision, config)

    profiler = LatencyProfiler(
        warmup_iterations=warmup_iterations,
        iterations=iterations,
    )

    quantize, dequantize = profiler.profile_quantization(quantizer, weights)

    return {
        "precision": str(precision),
        "granularity": (
            config.granularity.value if config is not None else "per_tensor"
        ),
        "device": str(weights.device),
        "shape": list(weights.shape),
        "elements": weights.numel(),
        "quantize": summarize(quantize),
        "dequantize": summarize(dequantize),
        "observations": _observations(quantize, dequantize),
        "caveat": (
            "Conversion latency only. No format here is computed in: the "
            "payload is decoded to float32 before any arithmetic, so none of "
            "this is inference acceleration."
        ),
    }


def _observations(quantize, dequantize) -> list[str]:

    observations = []

    if quantize.median_ms > 0:

        ratio = quantize.cold_start_ms / quantize.median_ms

        if ratio > 2:
            observations.append(
                f"Cold start is {ratio:.1f}x the steady-state median "
                f"({quantize.cold_start_ms:.3f} ms against "
                f"{quantize.median_ms:.3f} ms). On MPS this is kernel "
                f"compilation and lazy allocation; it is paid once per "
                f"process, which is why it is timed separately."
            )

    if dequantize.median_ms > 0 and quantize.median_ms > 0:

        observations.append(
            f"Decoding is "
            f"{quantize.median_ms / dequantize.median_ms:.1f}x "
            f"{'faster' if dequantize.median_ms < quantize.median_ms else 'slower'} "
            f"than encoding. Encoding has to find a scale and round; "
            f"decoding is a multiply, or a single gather for a codebook "
            f"format."
        )

    if not quantize.is_steady:
        observations.append(
            f"The spread is wide — standard deviation is "
            f"{quantize.standard_deviation_ms / quantize.median_ms:.0%} of "
            f"the median — so the median should not be read as typical. "
            f"More iterations, or a quieter machine, would help."
        )

    return observations


def compare_devices(
    weights: torch.Tensor,
    precision,
    config=None,
    warmup_iterations: int = DEFAULT_WARMUP,
    iterations: int = DEFAULT_ITERATIONS,
) -> dict:
    """The same work on every device present.

    The comparison is informative and the *explanation* is not available
    here: CPU beats MPS for these kernels on this machine, and the usual
    account — per-kernel launch overhead dominating at this tensor size — is
    a hypothesis this repository does not test. It is labelled as one.
    """

    devices = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    rows = []

    for device in devices:

        moved = weights.to(device)

        result = profile_quantization(
            moved,
            precision,
            config,
            warmup_iterations=warmup_iterations,
            iterations=iterations,
        )

        rows.append(
            {
                "device": str(device),
                "quantize_median_ms": result["quantize"]["median_ms"],
                "quantize_cold_start_ms": result["quantize"][
                    "cold_start_ms"
                ],
                "dequantize_median_ms": result["dequantize"]["median_ms"],
                "items_per_second": result["quantize"]["items_per_second"],
            }
        )

    fastest = min(rows, key=lambda row: row["quantize_median_ms"]["value"])

    return {
        "rows": rows,
        "fastest": fastest["device"],
        "hypothesis": (
            "Where a GPU backend is slower than the CPU for work like this, "
            "the usual explanation is that per-kernel launch and dispatch "
            "overhead dominates at these tensor sizes. That is a hypothesis "
            "and is not measured here: confirming it needs a device-level "
            "profiler and a size sweep, neither of which this repository "
            "runs."
        ),
        "caveat": (
            "A device that cannot hold the format is absent from this table "
            "rather than silently replaced by another one."
        ),
    }


def percentile_demonstration(samples) -> dict:
    """Show how nearest-rank percentiles behave, using the engine's own.

    Worth its own demonstration because it explains why P95 and P99 are
    often identical in these reports: with ten samples there is no
    interpolation and only ten possible answers.
    """

    values = [float(sample) for sample in samples]

    if not values:
        raise ValueError("At least one sample is needed")

    if len(values) > limits.MAX_BENCHMARK_ITERATIONS:
        raise limits.LimitExceeded(
            "sample count", len(values), limits.MAX_BENCHMARK_ITERATIONS
        )

    ranks = (50.0, 90.0, 95.0, 99.0, 100.0)

    ordered = sorted(values)

    rows = []

    for rank in ranks:

        import math

        index = math.ceil(rank / 100 * len(values)) - 1

        rows.append(
            {
                "rank": rank,
                "index": index,
                "value": numbers.number(percentile(values, rank)).as_dict(),
                "formula": (
                    f"ceil({rank}/100 x {len(values)}) - 1 = {index}"
                ),
            }
        )

    distinct = len({row["value"]["value"] for row in rows})

    return {
        "sample_count": len(values),
        "sorted_samples": numbers.sequence(ordered),
        "rows": rows,
        "distinct_results": distinct,
        "explanation": (
            f"Nearest-rank with no interpolation: each percentile is an "
            f"index into the sorted samples, so every value reported was "
            f"actually observed. With {len(values)} samples these "
            f"{len(ranks)} ranks produced {distinct} distinct values — "
            f"which is why P95 and P99 so often coincide in a ten-iteration "
            f"benchmark, and why the iteration count is always reported "
            f"alongside."
        ),
        "source": "performance_toolkit.instrumentation.latency.percentile",
    }
