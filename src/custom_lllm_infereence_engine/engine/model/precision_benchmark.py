import statistics
from time import perf_counter

import torch

MATRIX_SIZE = 1024
WARMUP_ITERATIONS = 10
BENCHMARK_ITERATIONS = 50

PRECISIONS = {
    "FP32": torch.float32,
    "FP16": torch.float16,
    "BF16": torch.bfloat16,
}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()


def get_devices() -> list[torch.device]:
    devices = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    return devices


def test_precision(
    device: torch.device,
    precision_name: str,
    dtype: torch.dtype,
    input_a: torch.Tensor,
    input_b: torch.Tensor,
    reference: torch.Tensor,
) -> dict:
    print("\n" + "=" * 65)
    print(f"Device: {device} | Precision: {precision_name}")
    print("=" * 65)

    try:
        with torch.inference_mode():

            # 1. Allocate tensors
            a = input_a.to(device=device, dtype=dtype)
            b = input_b.to(device=device, dtype=dtype)

            synchronize(device)

            print("Tensor allocation: SUCCESS")
            print(f"Tensor device: {a.device}")
            print(f"Tensor dtype: {a.dtype}")
            print(f"Tensor shape: {a.shape}")

            # 2. Calculate tensor memory
            bytes_per_element = a.element_size()
            tensor_memory = a.numel() * bytes_per_element

            print(f"Bytes per element: {bytes_per_element}")
            print(f"Memory per tensor: " f"{tensor_memory / 1024 ** 2:.2f} MiB")

            # 3. Warmup
            for _ in range(WARMUP_ITERATIONS):
                output = a @ b

            synchronize(device)

            print("Warmup: SUCCESS")

            # 4. Benchmark matrix multiplication
            latencies = []

            for _ in range(BENCHMARK_ITERATIONS):
                synchronize(device)

                start = perf_counter()

                output = a @ b

                synchronize(device)

                elapsed = perf_counter() - start
                latencies.append(elapsed)

            mean_latency = statistics.mean(latencies)
            median_latency = statistics.median(latencies)
            min_latency = min(latencies)
            max_latency = max(latencies)

            sorted_latencies = sorted(latencies)

            p95_index = min(
                len(sorted_latencies) - 1,
                int(0.95 * len(sorted_latencies)),
            )

            p95_latency = sorted_latencies[p95_index]

            # 5. Calculate effective throughput
            flops = 2 * MATRIX_SIZE**3

            gflops = flops / mean_latency / 1e9

            # 6. Compare numerical accuracy
            result = output.to(
                device="cpu",
                dtype=torch.float32,
            )

            absolute_error = (result - reference).abs()

            mean_absolute_error = absolute_error.mean().item()

            max_absolute_error = absolute_error.max().item()

            relative_l2_error = (
                torch.linalg.vector_norm(result - reference)
                / torch.linalg.vector_norm(reference).clamp_min(1e-8)
            ).item()

            # 7. Numerical stability
            nan_count = torch.isnan(result).sum().item()
            inf_count = torch.isinf(result).sum().item()

            # 8. Print results
            print("\nPerformance:")
            print(f"Mean:   {mean_latency * 1000:.4f} ms")
            print(f"Median: {median_latency * 1000:.4f} ms")
            print(f"Min:    {min_latency * 1000:.4f} ms")
            print(f"Max:    {max_latency * 1000:.4f} ms")
            print(f"P95:    {p95_latency * 1000:.4f} ms")
            print(f"Throughput: {gflops:.2f} GFLOPS")

            print("\nNumerical accuracy:")
            print(f"Mean absolute error: {mean_absolute_error:.8f}")
            print(f"Max absolute error:  {max_absolute_error:.8f}")
            print(f"Relative L2 error:   {relative_l2_error:.8f}")

            print("\nNumerical stability:")
            print(f"NaN count: {nan_count}")
            print(f"Inf count: {inf_count}")

            status = "PASS" if nan_count == 0 and inf_count == 0 else "FAIL"

            print(f"\nStatus: {status}")

            return {
                "device": str(device),
                "precision": precision_name,
                "status": status,
                "memory_mib": tensor_memory / 1024**2,
                "latency_ms": mean_latency * 1000,
                "p95_ms": p95_latency * 1000,
                "gflops": gflops,
                "relative_error": relative_l2_error,
            }

    except Exception as error:

        print(f"Status: FAILED")
        print(f"Error: {error}")

        return {
            "device": str(device),
            "precision": precision_name,
            "status": "FAILED",
            "error": str(error),
        }


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 110)
    print("PRECISION BENCHMARK SUMMARY")
    print("=" * 110)

    print(
        f"{'Device':<10}"
        f"{'Precision':<12}"
        f"{'Status':<10}"
        f"{'MiB/tensor':>12}"
        f"{'Mean ms':>12}"
        f"{'P95 ms':>12}"
        f"{'GFLOPS':>12}"
        f"{'Rel. Error':>15}"
    )

    print("-" * 110)

    for result in results:

        if "latency_ms" not in result:
            print(
                f"{result['device']:<10}"
                f"{result['precision']:<12}"
                f"{result['status']:<10}"
            )
            continue

        print(
            f"{result['device']:<10}"
            f"{result['precision']:<12}"
            f"{result['status']:<10}"
            f"{result['memory_mib']:>12.2f}"
            f"{result['latency_ms']:>12.4f}"
            f"{result['p95_ms']:>12.4f}"
            f"{result['gflops']:>12.2f}"
            f"{result['relative_error']:>15.8f}"
        )

    print("=" * 110)


def main() -> None:
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("MPS available:", torch.backends.mps.is_available())

    print(f"Matrix size: {MATRIX_SIZE} x {MATRIX_SIZE}")
    print(f"Warmup iterations: {WARMUP_ITERATIONS}")
    print(f"Benchmark iterations: {BENCHMARK_ITERATIONS}")

    torch.manual_seed(42)

    # Generate identical inputs for every precision.
    input_a = torch.randn(
        MATRIX_SIZE,
        MATRIX_SIZE,
        dtype=torch.float32,
        device="cpu",
    )

    input_b = torch.randn(
        MATRIX_SIZE,
        MATRIX_SIZE,
        dtype=torch.float32,
        device="cpu",
    )

    # FP32 CPU reference for numerical comparison.
    torch.set_float32_matmul_precision("highest")

    with torch.inference_mode():
        reference = input_a @ input_b

    results = []

    for device in get_devices():
        for precision_name, dtype in PRECISIONS.items():
            result = test_precision(
                device=device,
                precision_name=precision_name,
                dtype=dtype,
                input_a=input_a,
                input_b=input_b,
                reference=reference,
            )

            results.append(result)

    print_summary(results)


if __name__ == "__main__":
    main()
