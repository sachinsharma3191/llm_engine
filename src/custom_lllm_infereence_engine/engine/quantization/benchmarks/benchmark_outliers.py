"""Q10.8: how quantization granularity copes with outliers.

Holds the weights fixed and varies the outlier magnitude, the outlier
fraction and the scaling granularity, reporting error separately for the
amplified elements and for everything else.

The split matters because the overall relative L2 can *improve* as outliers
grow — the norm it divides by grows faster than the error does — while the
ordinary weights are being destroyed. Only the non-outlier column shows that.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .benchmarks.benchmark_outliers --profile standard
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    MemoryMetrics,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.outlier_workloads import (
    analyse_outliers,
    build_workload,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.profiles import (
    get_profile,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    BenchmarkReport,
    print_table,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    LatencyProfiler,
)


@torch.no_grad()
def run_case(workload, precision, label, config, device, profiler):
    """One (workload, format, granularity) cell."""

    quantizer = QuantizerRegistry.get(precision, config)

    quantization, dequantization = profiler.profile_quantization(
        quantizer, workload.weights
    )

    quantized = quantizer.quantize(workload.weights)
    reconstructed = quantizer.dequantize(quantized)

    breakdown = analyse_outliers(
        workload.weights, reconstructed, workload.outlier_mask
    )

    memory = MemoryMetrics.from_quantized(quantized)

    row = {
        "case": f"{precision.value}/{label}/{workload.spec.label}",
        "distribution": workload.spec.distribution.value,
        "magnitude_multiplier": workload.spec.magnitude_multiplier,
        "outlier_percentage": workload.spec.outlier_percentage,
        "placement": workload.spec.placement.value,
        "outlier_count": workload.outlier_count,
        "precision": precision.value,
        "granularity": label,
        "device": str(device),
        "bits_per_weight": memory.effective_bits_per_weight,
        "compression_ratio": memory.compression_ratio,
        "quantization_ms": quantization.median_ms,
        "dequantization_ms": dequantization.median_ms,
        **breakdown.as_dict(),
        **{f"weight_{k}": v for k, v in workload.percentiles().items()},
    }

    # Nothing large is kept between cases.
    del quantized, reconstructed

    return row


def run(profile, device, seed):

    report = BenchmarkReport(
        name="q10.8-outlier-sensitivity",
        profile=profile.name.value,
        seed=seed,
        settings={
            "shapes": [list(shape) for shape in profile.synthetic_shapes],
            "warmup_iterations": profile.warmup_iterations,
            "measured_iterations": profile.measured_iterations,
            "device": str(device),
        },
    )

    profiler = LatencyProfiler(
        warmup_iterations=profile.warmup_iterations,
        iterations=profile.measured_iterations,
    )

    for shape in profile.synthetic_shapes:

        for spec in profile.outlier_specs:

            # One tensor per spec, shared by every format and granularity.
            workload = build_workload(spec, shape, device)

            for precision in profile.precisions:

                reason = QuantizationCapabilities.get_unsupported_reason(
                    precision, device
                )

                for label, config in profile.granularities:

                    identifier = {
                        "case": f"{precision.value}/{label}/{spec.label}",
                        "precision": precision.value,
                        "granularity": label,
                        "device": str(device),
                    }

                    if reason is not None:
                        report.add_skip(reason, **identifier)
                        continue

                    try:
                        report.add_pass(
                            **run_case(
                                workload,
                                precision,
                                label,
                                config,
                                device,
                                profiler,
                            )
                        )

                    except Exception as error:
                        report.add_failure(error, **identifier)

            del workload

    return report


def print_summary(report):

    passing = report.of_status("PASS")

    if not passing:
        return

    print("\n" + "=" * 118)
    print("OUTLIER SENSITIVITY: error on amplified weights against the rest")
    print("=" * 118)

    columns = [
        ("case", "case", ""),
        ("relative_l2_percentage", "overall L2 %", ".4f"),
        ("outlier_relative_l2_percentage", "outlier L2 %", ".4f"),
        ("non_outlier_relative_l2_percentage", "other L2 %", ".4f"),
        ("cosine_similarity", "cosine", ".6f"),
        ("collapse_percentage", "collapsed %", ".3f"),
        ("bits_per_weight", "bits/w", ".3f"),
    ]

    # Group the table by workload so granularities sit side by side.
    for spec_label in dict.fromkeys(
        row["case"].split("/", 2)[2] for row in passing
    ):
        subset = [
            row for row in passing if row["case"].endswith(spec_label)
        ]
        print(f"\nWorkload: {spec_label}")
        print_table(subset, columns)


def parse_arguments(argv):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--profile", default="standard")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default=None)
    parser.add_argument("--csv", default=None)

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    profile = get_profile(arguments.profile)

    device = (
        torch.device(arguments.device)
        if arguments.device
        else DeviceManager.detect_device()
    )

    print("#" * 118)
    print(f"Q10.8 OUTLIER SENSITIVITY | profile {profile.name.value} | {device}")
    print("#" * 118)

    report = run(profile, device, arguments.seed)

    print_summary(report)
    report.print_totals()

    if arguments.json:
        report.write_json(arguments.json)
        print(f"\nJSON written to {arguments.json}")

    if arguments.csv:
        report.write_csv(arguments.csv)
        print(f"CSV written to {arguments.csv}")

    if report.totals["failed"]:
        raise SystemExit(1)

    return report


if __name__ == "__main__":
    main()
