from statistics import median
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.quantization.quantizers import *
from custom_lllm_infereence_engine.engine.quantization.quantizers.int4 import INT4Quantizer
from custom_lllm_infereence_engine.engine.quantization.quantizers.int8 import INT8Quantizer
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import NF4Quantizer
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint4 import UINT4Quantizer
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint8 import UINT8Quantizer

QUANTIZERS = {
    "INT8": INT8Quantizer,
    "UINT8": UINT8Quantizer,
    "INT4": INT4Quantizer,
    "UINT4": UINT4Quantizer,
    "FP8_E4M3": FP8E4M3Quantizer,
    "FP8_E5M2": FP8E5M2Quantizer,
    "FP8_E4M3FNUZ": FP8E4M3FNUZQuantizer,
    "FP8_E5M2FNUZ": FP8E5M2FNUZQuantizer,
    "FP4_E2M1": FP4E2M1Quantizer,
    "NF4": NF4Quantizer,
}

WARMUP = 3
ITERATIONS = 10
MIB = 1024 ** 2


def benchmark_operation(operation, device):
    for _ in range(WARMUP):
        result = operation()
        DeviceManager.synchronize(device)
        del result

    timings = []

    for _ in range(ITERATIONS):
        DeviceManager.synchronize(device)

        start = perf_counter()

        result = operation()

        DeviceManager.synchronize(device)

        timings.append(
            (perf_counter() - start) * 1000
        )

        del result

    return median(timings)


@torch.no_grad()
def benchmark_quantizer(name, quantizer, weights):
    device = weights.device

    quantization_ms = benchmark_operation(
        lambda: quantizer.quantize(weights),
        device,
    )

    quantized = quantizer.quantize(weights)

    dequantization_ms = benchmark_operation(
        lambda: quantizer.dequantize(quantized),
        device,
    )

    reconstructed = quantizer.dequantize(
        quantized
    )

    assert reconstructed.shape == weights.shape
    assert reconstructed.device == weights.device
    assert torch.isfinite(reconstructed).all().item()

    original = weights.float()
    recovered = reconstructed.float()

    error = original - recovered

    mae = error.abs().mean().item()

    max_error = error.abs().max().item()

    rmse = error.square().mean().sqrt().item()

    original_norm = torch.linalg.vector_norm(
        original
    ).item()

    error_norm = torch.linalg.vector_norm(
        error
    ).item()

    relative_l2 = (
        error_norm / original_norm
        if original_norm > 0
        else 0.0 if error_norm == 0 else float("inf")
    )

    return {
        "name": name,
        "memory_mib": (
                quantized.total_memory_bytes / MIB
        ),
        "compression": quantized.compression_ratio,
        "reduction": (
            quantized.memory_reduction_percentage
        ),
        "quantization_ms": quantization_ms,
        "dequantization_ms": dequantization_ms,
        "mae": mae,
        "max_error": max_error,
        "rmse": rmse,
        "relative_l2": relative_l2,
    }


def print_results(results):
    print(
        f"{'Format':<18}"
        f"{'MiB':>10}"
        f"{'Ratio':>9}"
        f"{'Saving %':>10}"
        f"{'Quant ms':>12}"
        f"{'Dequant ms':>12}"
        f"{'Rel L2 %':>12}"
    )

    print("-" * 83)

    for r in results:
        print(
            f"{r['name']:<18}"
            f"{r['memory_mib']:>10.4f}"
            f"{r['compression']:>8.2f}x"
            f"{r['reduction']:>10.2f}"
            f"{r['quantization_ms']:>12.4f}"
            f"{r['dequantization_ms']:>12.4f}"
            f"{r['relative_l2'] * 100:>12.4f}"
        )

    print("\n--- Numerical Accuracy ---")

    print(
        f"{'Format':<18}"
        f"{'MAE':>14}"
        f"{'Max Error':>14}"
        f"{'RMSE':>14}"
    )

    print("-" * 60)

    for r in results:
        print(
            f"{r['name']:<18}"
            f"{r['mae']:>14.8f}"
            f"{r['max_error']:>14.8f}"
            f"{r['rmse']:>14.8f}"
        )

    if results:
        best_accuracy = min(
            results,
            key=lambda r: r["relative_l2"],
        )

        best_compression = max(
            results,
            key=lambda r: r["compression"],
        )

        fastest = min(
            results,
            key=lambda r: r["quantization_ms"],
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
            fastest["name"],
        )


def run_benchmark(device, weights):
    print("\n" + "=" * 83)

    print("Device:", device)
    print("Dtype:", weights.dtype)
    print("Shape:", tuple(weights.shape))
    print("Parameters:", f"{weights.numel():,}")

    print(
        "Original memory:",
        weights.numel() * weights.element_size() / MIB,
        "MiB",
    )

    print("=" * 83)

    results = []
    failures = []

    for name, quantizer in QUANTIZERS.items():

        print(f"Running {name}...", flush=True)

        try:

            result = benchmark_quantizer(
                name,
                quantizer,
                weights,
            )

            results.append(result)

        except Exception as exc:

            failures.append((name, str(exc)))

            print(f"FAILED: {name}: {exc}")

    print_results(results)

    print(
        f"\nSuccessful: {len(results)}/{len(QUANTIZERS)}"
    )

    for name, error in failures:
        print(f"Failed: {name}: {error}")

    return len(failures)


def main():
    torch.manual_seed(42)

    # Start with a manageable tensor.
    shape = (1024, 1024)

    devices = [torch.device("cpu")]

    detected_device = DeviceManager.detect_device()

    if detected_device.type != "cpu":
        devices.append(detected_device)

    # Use identical source values across devices.
    reference = torch.randn(
        shape,
        dtype=torch.float32,
    )

    failures = 0

    for dtype in [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ]:

        source = reference.to(dtype)

        for device in devices:
            weights = source.to(device)

            failures += run_benchmark(
                device,
                weights,
            )

            del weights

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
