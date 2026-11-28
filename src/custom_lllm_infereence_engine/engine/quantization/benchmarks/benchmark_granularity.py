"""Q9: what quantization granularity costs and what it buys.

Holds the numerical format fixed and varies only the granularity, over
identical source tensors, so the comparison isolates the scaling strategy.

Reuses the timing, synchronization and status vocabulary from
benchmark_quantization rather than restating them.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \\
        .benchmarks.benchmark_granularity

    ... --large          also run (4096, 4096)
    ... --dtypes fp32,fp16,bf16
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_quantization import (
    FAILED,
    MIB,
    PASS,
    SKIPPED,
    benchmark_operation,
    synchronize,
)
from custom_lllm_infereence_engine.engine.quantization.analysis.analyzer import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

# The formats where the scaling strategy actually changes the answer.
FORMATS = [
    PrecisionType.INT8,
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.NF4,
    PrecisionType.FP4_E2M1,
    PrecisionType.FP8_E4M3,
]

GRANULARITIES = [
    ("per_tensor", QuantizationConfig(granularity=PER_TENSOR)),
    ("per_channel", QuantizationConfig(granularity=PER_CHANNEL)),
    ("group_32", QuantizationConfig(granularity=PER_GROUP, group_size=32)),
    ("group_64", QuantizationConfig(granularity=PER_GROUP, group_size=64)),
    ("group_128", QuantizationConfig(granularity=PER_GROUP, group_size=128)),
    ("group_256", QuantizationConfig(granularity=PER_GROUP, group_size=256)),
]

DEFAULT_SHAPES = [(1024, 1024), (1024, 1001)]
LARGE_SHAPE = (4096, 4096)

DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


# ============================================================
# SOURCE TENSORS
# ============================================================


def normal_weights(shape, generator):
    return torch.randn(shape, generator=generator)


def outlier_weights(shape, generator):
    """Channels at very different magnitudes, plus a few lone spikes.

    This is the distribution a single per-tensor scale handles worst: one
    large channel stretches the scale and flattens every small one.
    """

    tensor = torch.randn(shape, generator=generator)

    rows = shape[0]

    # Every eighth channel is two orders of magnitude larger.
    tensor[::8] *= 200.0

    # A handful of isolated spikes.
    tensor[rows // 3, shape[1] // 2] = 500.0
    tensor[rows // 2, 0] = -750.0

    return tensor


DISTRIBUTIONS = [
    ("normal", normal_weights),
    ("outlier", outlier_weights),
]


# ============================================================
# MEASUREMENT
# ============================================================


@torch.no_grad()
def measure(precision, config, weights, device):
    """Quantize and reconstruct once, timing each direction separately."""

    quantizer = QuantizerRegistry.get(precision, config)

    quantization_ms = benchmark_operation(
        lambda: quantizer.quantize(weights),
        device,
    )

    quantized = quantizer.quantize(weights)

    dequantization_ms = benchmark_operation(
        lambda: quantizer.dequantize(quantized),
        device,
    )

    reconstructed = quantizer.dequantize(quantized)

    if reconstructed.shape != weights.shape:
        raise ValueError("Shape mismatch")

    if reconstructed.dtype != weights.dtype:
        raise ValueError("Dtype mismatch")

    if reconstructed.device != weights.device:
        raise ValueError("Device mismatch")

    # Centralized analysis over the reconstruction already computed above.
    analysis = QuantizationAnalyzer.analyze(
        weights,
        quantized,
        reconstructed=reconstructed,
    )

    error = analysis.error
    memory = analysis.memory

    layout = quantized.layout

    return {
        "status": PASS,
        "scales": quantized.scale.numel() if quantized.scale is not None else 0,
        "zero_points": (
            quantized.zero_point.numel()
            if quantized.zero_point is not None
            else 0
        ),
        "padding": memory.padding_elements,
        "payload_bytes": memory.quantized_data_memory_bytes,
        "metadata_bytes": memory.total_metadata_memory_bytes,
        "total_bytes": memory.total_quantized_memory_bytes,
        "bits_per_weight": memory.effective_bits_per_weight,
        "compression": memory.compression_ratio,
        "reduction": memory.memory_reduction_percentage,
        "metadata_overhead": memory.metadata_overhead_percentage,
        "mae": error.mean_absolute_error,
        "max_error": error.max_absolute_error,
        "mse": error.mean_squared_error,
        "rmse": error.root_mean_squared_error,
        "relative_l2": error.relative_l2_error,
        "relative_l2_percentage": error.relative_l2_error_percentage,
        "cosine_similarity": error.cosine_similarity,
        "quantization_ms": quantization_ms,
        "dequantization_ms": dequantization_ms,
        "groups": layout.num_groups if layout is not None else 1,
    }


# ============================================================
# REPORTING
# ============================================================


def print_block(device, dtype, shape, distribution, rows):

    print("\n" + "=" * 132)
    print(
        f"Device: {device} | Source dtype: {dtype} | "
        f"Shape: {shape} | Distribution: {distribution}"
    )
    print("=" * 132)

    print(
        f"{'format':<11}{'granularity':<13}{'group':>6}{'scales':>9}{'zps':>9}"
        f"{'pad':>8}{'payload':>11}{'meta':>10}{'total':>11}"
        f"{'bits/w':>8}{'ratio':>8}{'save %':>8}{'meta %':>8}"
    )
    print("-" * 132)

    for row in rows:

        if row["status"] != PASS:
            print(
                f"{row['format']:<11}{row['granularity']:<13}"
                f"{row['status']:>6}  {row['reason'][:90]}"
            )
            continue

        print(
            f"{row['format']:<11}{row['granularity']:<13}"
            f"{str(row['group_size'] or '-'):>6}"
            f"{row['scales']:>9,}{row['zero_points']:>9,}{row['padding']:>8,}"
            f"{row['payload_bytes'] / MIB:>10.4f}M"
            f"{row['metadata_bytes'] / MIB:>9.4f}M"
            f"{row['total_bytes'] / MIB:>10.4f}M"
            f"{row['bits_per_weight']:>8.3f}{row['compression']:>7.2f}x"
            f"{row['reduction']:>8.2f}{row['metadata_overhead']:>8.2f}"
        )

    print(f"\n{'format':<11}{'granularity':<13}{'MAE':>14}{'max err':>12}"
          f"{'MSE':>14}{'RMSE':>13}{'rel L2 %':>11}{'cosine':>11}"
          f"{'quant ms':>10}{'dequant ms':>11}")
    print("-" * 132)

    for row in rows:

        if row["status"] != PASS:
            continue

        cosine = (
            "undefined"
            if row["cosine_similarity"] is None
            else f"{row['cosine_similarity']:.7f}"
        )

        print(
            f"{row['format']:<11}{row['granularity']:<13}"
            f"{row['mae']:>14.8f}{row['max_error']:>12.5f}"
            f"{row['mse']:>14.8f}{row['rmse']:>13.8f}"
            f"{row['relative_l2_percentage']:>11.5f}{cosine:>11}"
            f"{row['quantization_ms']:>10.4f}{row['dequantization_ms']:>11.4f}"
        )


def print_improvement(rows):
    """How much finer scaling bought, per format, against per-tensor."""

    passing = [row for row in rows if row["status"] == PASS]

    if not passing:
        return

    print(f"\n{'format':<11}{'per-tensor L2 %':>18}{'best L2 %':>12}"
          f"{'best granularity':>20}{'error cut':>12}{'bits/w cost':>13}")
    print("-" * 132)

    formats = []
    for row in passing:
        if row["format"] not in formats:
            formats.append(row["format"])

    for name in formats:

        candidates = [row for row in passing if row["format"] == name]

        baseline = next(
            (row for row in candidates if row["granularity"] == "per_tensor"),
            None,
        )

        if baseline is None:
            continue

        best = min(candidates, key=lambda row: row["relative_l2"])

        factor = (
            baseline["relative_l2"] / best["relative_l2"]
            if best["relative_l2"] > 0
            else float("inf")
        )

        print(
            f"{name:<11}{baseline['relative_l2'] * 100:>18.5f}"
            f"{best['relative_l2'] * 100:>12.5f}{best['granularity']:>20}"
            f"{factor:>11.2f}x"
            f"{best['bits_per_weight'] - baseline['bits_per_weight']:>+13.3f}"
        )


# ============================================================
# RUNNER
# ============================================================


@torch.no_grad()
def run(devices, dtypes, shapes):

    totals = {"tests": 0, PASS: 0, SKIPPED: 0, FAILED: 0}

    for shape in shapes:

        for distribution_name, build in DISTRIBUTIONS:

            # One source tensor per (shape, distribution), shared by every
            # device, dtype and granularity so the comparison is fair.
            generator = torch.Generator().manual_seed(42)
            reference = build(shape, generator)

            for dtype in dtypes:

                source = reference.to(dtype)

                for device in devices:

                    weights = source.to(device)

                    rows = []

                    for precision in FORMATS:

                        reason = QuantizationCapabilities.get_unsupported_reason(
                            precision,
                            device,
                        )

                        for label, config in GRANULARITIES:

                            totals["tests"] += 1

                            row = {
                                "format": precision.value,
                                "granularity": label,
                                "group_size": (
                                    config.group_size
                                    if config.granularity is PER_GROUP
                                    else None
                                ),
                            }

                            if reason is not None:
                                row.update(status=SKIPPED, reason=reason)
                                totals[SKIPPED] += 1
                                rows.append(row)
                                continue

                            try:
                                row.update(
                                    measure(precision, config, weights, device)
                                )
                                totals[PASS] += 1

                            except Exception as error:
                                row.update(
                                    status=FAILED,
                                    reason=f"{type(error).__name__}: {error}",
                                )
                                totals[FAILED] += 1

                            rows.append(row)

                    print_block(device, dtype, shape, distribution_name, rows)
                    print_improvement(rows)

                    del weights

                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    synchronize(device)

    return totals


def parse_arguments(argv):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--large",
        action="store_true",
        help=f"also benchmark {LARGE_SHAPE}",
    )
    parser.add_argument(
        "--dtypes",
        default="fp32",
        help="comma-separated source dtypes from fp32, fp16, bf16",
    )

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    dtypes = []

    for name in arguments.dtypes.split(","):

        name = name.strip()

        if name not in DTYPES:
            raise SystemExit(f"Unknown dtype {name!r}; pick from {sorted(DTYPES)}")

        dtypes.append(DTYPES[name])

    shapes = list(DEFAULT_SHAPES)

    if arguments.large:
        shapes.append(LARGE_SHAPE)

    devices = [torch.device("cpu")]

    detected = DeviceManager.detect_device()

    if detected.type != "cpu":
        devices.append(detected)

    print("#" * 132)
    print("Q9 GRANULARITY COMPARISON")
    print(f"torch {torch.__version__} | devices {[str(d) for d in devices]}")
    print(f"shapes {shapes} | dtypes {[str(d) for d in dtypes]}")
    print("#" * 132)

    totals = run(devices, dtypes, shapes)

    print("\n" + "=" * 132)
    print("GRANULARITY BENCHMARK COMPLETED")
    print(f"Total tests: {totals['tests']}")
    print(f"Successful:  {totals[PASS]}")
    print(f"Skipped:     {totals[SKIPPED]}")
    print(f"Failed:      {totals[FAILED]}")
    print("=" * 132)

    if totals[FAILED]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
