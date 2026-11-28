from statistics import median
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.analysis.analyzer import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PASS = "PASS"
SKIPPED = "SKIPPED"
FAILED = "FAILED"

# ============================================================
# CONFIGURATION
# ============================================================

WARMUP = 3
ITERATIONS = 10

MIB = 1024**2

SOURCE_DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
]

# Benchmark every precision in the enum.
PRECISIONS = list(PrecisionType)


# ============================================================
# DEVICE SYNCHRONIZATION
# ============================================================


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()

    else:
        DeviceManager.synchronize(device)


# ============================================================
# TIMING
# ============================================================


def benchmark_operation(operation, device):
    # Warmup
    for _ in range(WARMUP):
        result = operation()

        synchronize(device)

        del result

    timings = []

    # Measurement
    for _ in range(ITERATIONS):
        synchronize(device)

        start = perf_counter()

        result = operation()

        synchronize(device)

        elapsed = (perf_counter() - start) * 1000

        timings.append(elapsed)

        del result

    return median(timings)


# ============================================================
# QUANTIZATION BENCHMARK
# ============================================================


@torch.no_grad()
def benchmark_quantizer(
    precision,
    quantizer,
    weights,
):
    device = weights.device

    # --------------------------------------------------------
    # Quantization timing
    # --------------------------------------------------------

    quantization_ms = benchmark_operation(
        lambda: quantizer.quantize(weights),
        device,
    )

    # Create actual quantized representation.
    quantized = quantizer.quantize(weights)

    # --------------------------------------------------------
    # Dequantization timing
    # --------------------------------------------------------

    dequantization_ms = benchmark_operation(
        lambda: quantizer.dequantize(quantized),
        device,
    )

    reconstructed = quantizer.dequantize(quantized)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    assert reconstructed.shape == weights.shape, "Shape mismatch"

    assert reconstructed.device == weights.device, "Device mismatch"

    assert reconstructed.dtype == weights.dtype, "Dtype mismatch"

    if not torch.isfinite(reconstructed).all().item():
        raise ValueError("Reconstructed tensor contains NaN or Inf")

    # --------------------------------------------------------
    # Numerical accuracy
    # --------------------------------------------------------

    # One centralized analysis, reusing the reconstruction already in hand
    # rather than computing the formulas here a second time.
    analysis = QuantizationAnalyzer.analyze(
        weights,
        quantized,
        reconstructed=reconstructed,
    )

    error = analysis.error
    memory = analysis.memory

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    return {
        "name": precision.value,
        "implementation": quantizer.implementation,
        "dtype": str(quantized.data.dtype),
        "data_memory": memory.quantized_data_memory_bytes,
        "metadata_memory": memory.total_metadata_memory_bytes,
        "memory_bytes": memory.total_quantized_memory_bytes,
        "memory_mib": memory.total_quantized_memory_bytes / MIB,
        "original_memory": memory.original_memory_bytes,
        "compression": memory.compression_ratio,
        "reduction": memory.memory_reduction_percentage,
        "bits_per_weight": memory.effective_bits_per_weight,
        "metadata_overhead": memory.metadata_overhead_percentage,
        "quantization_ms": quantization_ms,
        "dequantization_ms": dequantization_ms,
        "mae": error.mean_absolute_error,
        "max_error": error.max_absolute_error,
        "mse": error.mean_squared_error,
        "rmse": error.root_mean_squared_error,
        "relative_l2": error.relative_l2_error,
        "relative_l2_percentage": error.relative_l2_error_percentage,
        "cosine_similarity": error.cosine_similarity,
    }


# ============================================================
# RESULT DISPLAY
# ============================================================


def print_results(results):
    if not results:
        print("\nNo successful quantizers.")
        return

    print("\n" + "=" * 115)

    print(
        f"{'Format':<17}"
        f"{'Impl':<11}"
        f"{'Data MiB':>11}"
        f"{'Meta MiB':>11}"
        f"{'Total MiB':>12}"
        f"{'Ratio':>9}"
        f"{'Saving %':>10}"
        f"{'bits/w':>9}"
        f"{'meta %':>9}"
        f"{'Quant ms':>11}"
        f"{'Dequant ms':>12}"
    )

    print("-" * 126)

    for r in results:
        print(
            f"{r['name']:<17}"
            f"{r['implementation']:<11}"
            f"{r['data_memory'] / MIB:>11.4f}"
            f"{r['metadata_memory'] / MIB:>11.4f}"
            f"{r['memory_mib']:>12.4f}"
            f"{r['compression']:>8.2f}x"
            f"{r['reduction']:>10.2f}"
            f"{r['bits_per_weight']:>9.3f}"
            f"{r['metadata_overhead']:>9.2f}"
            f"{r['quantization_ms']:>11.4f}"
            f"{r['dequantization_ms']:>12.4f}"
        )

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    print("\n--- Numerical Accuracy ---")

    print(
        f"{'Format':<17}{'MAE':>14}{'Max Error':>14}{'MSE':>14}{'RMSE':>14}"
        f"{'Relative L2 %':>17}{'Cosine':>12}"
    )

    print("-" * 80)

    for r in results:
        cosine = (
            "undefined"
            if r["cosine_similarity"] is None
            else f"{r['cosine_similarity']:.8f}"
        )

        print(
            f"{r['name']:<17}"
            f"{r['mae']:>14.8f}"
            f"{r['max_error']:>14.8f}"
            f"{r['mse']:>14.8f}"
            f"{r['rmse']:>14.8f}"
            f"{r['relative_l2_percentage']:>17.6f}"
            f"{cosine:>12}"
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    best_accuracy = min(
        results,
        key=lambda r: r["relative_l2"],
    )

    best_compression = max(
        results,
        key=lambda r: r["compression"],
    )

    fastest_quantization = min(
        results,
        key=lambda r: r["quantization_ms"],
    )

    fastest_dequantization = min(
        results,
        key=lambda r: r["dequantization_ms"],
    )

    print("\n--- Summary ---")

    print(
        "Best reconstruction accuracy:",
        best_accuracy["name"],
    )

    print(
        "Best compression:",
        best_compression["name"],
    )

    print(
        "Fastest quantization:",
        fastest_quantization["name"],
    )

    print(
        "Fastest dequantization:",
        fastest_dequantization["name"],
    )

    # --------------------------------------------------------
    # Actual memory consumption
    # --------------------------------------------------------

    original_memory = results[0]["original_memory"]

    smallest = min(results, key=lambda r: r["memory_bytes"])

    print("\n--- Actual Memory Consumption ---")

    print(f"Source tensor:        {original_memory / MIB:.4f} MiB")

    print(
        f"Smallest format:      {smallest['name']} at "
        f"{smallest['memory_bytes'] / MIB:.4f} MiB "
        f"({smallest['memory_bytes']:,} bytes)"
    )

    print(
        f"  payload {smallest['data_memory']:,} bytes"
        f" + metadata {smallest['metadata_memory']:,} bytes"
    )

    print(
        "Sum across benchmarked formats: "
        f"{sum(r['memory_bytes'] for r in results) / MIB:.4f} MiB"
    )


# ============================================================
# BENCHMARK RUNNER
# ============================================================


@torch.no_grad()
def run_benchmark(device, weights):
    print("\n" + "=" * 115)

    print("Device:", device)

    print("Source dtype:", weights.dtype)

    print("Shape:", tuple(weights.shape))

    print("Parameters:", f"{weights.numel():,}")

    original_memory = weights.numel() * weights.element_size()

    print(
        "Original memory:",
        f"{original_memory / MIB:.4f} MiB",
    )

    print("=" * 126)

    results = []

    skipped = []

    failures = []

    for precision in PRECISIONS:
        name = precision.value

        # Establish hardware support BEFORE running anything, so an
        # unsupported backend is a skip and never a failure.
        reason = QuantizationCapabilities.get_unsupported_reason(
            precision,
            device,
        )

        if reason is not None:
            skipped.append({"name": name, "reason": reason})

            print(f"{SKIPPED}: {name}: {reason}", flush=True)

            continue

        print(f"Running {name}...", flush=True)

        try:
            # Get quantizer through registry.
            quantizer = QuantizerRegistry.get(precision)

            result = benchmark_quantizer(
                precision,
                quantizer,
                weights,
            )

            results.append(result)

        except Exception as exc:
            # The format is supported, so this is an implementation defect.
            failures.append(
                {
                    "name": name,
                    "error": repr(exc),
                }
            )

            print(
                f"{FAILED}: {name}: {exc}",
                flush=True,
            )

    print_results(results)

    # --------------------------------------------------------
    # Failure summary
    # --------------------------------------------------------

    print("\n--- Benchmark Status ---")

    print(f"Total tests: {len(PRECISIONS)}")

    print(f"Successful:  {len(results)}")

    print(f"Skipped:     {len(skipped)}")

    print(f"Failed:      {len(failures)}")

    for skip in skipped:
        print(f"{SKIPPED}: {skip['name']} - {skip['reason']}")

    for failure in failures:
        print(f"{FAILED}: {failure['name']} - {failure['error']}")

    return {
        "results": results,
        "skipped": skipped,
        "failures": failures,
    }


# ============================================================
# MAIN
# ============================================================


def main():
    torch.manual_seed(42)

    # --------------------------------------------------------
    # Test configuration
    # --------------------------------------------------------

    shape = (1024, 1024)

    reference = torch.randn(
        shape,
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # Device detection
    # --------------------------------------------------------

    devices = [
        torch.device("cpu"),
    ]

    detected_device = DeviceManager.detect_device()

    if detected_device.type != "cpu":
        devices.append(detected_device)

    # --------------------------------------------------------
    # Benchmark
    # --------------------------------------------------------

    totals = {"tests": 0, "passed": 0, "skipped": 0, "failed": 0}

    for dtype in SOURCE_DTYPES:
        source = reference.to(dtype)

        for device in devices:
            weights = source.to(device)

            print("\n\n")

            print("#" * 126)

            print(f"BENCHMARK: {device} | {dtype}")

            print("#" * 126)

            benchmark_result = run_benchmark(
                device,
                weights,
            )

            totals["tests"] += len(PRECISIONS)
            totals["passed"] += len(benchmark_result["results"])
            totals["skipped"] += len(benchmark_result["skipped"])
            totals["failed"] += len(benchmark_result["failures"])

            del weights

            if device.type == "cuda":
                torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print("\n" + "=" * 115)

    print("BENCHMARK COMPLETED")

    print(f"Total tests: {totals['tests']}")

    print(f"Successful:  {totals['passed']}")

    print(f"Skipped:     {totals['skipped']}")

    print(f"Failed:      {totals['failed']}")

    print("=" * 126)

    if totals["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
