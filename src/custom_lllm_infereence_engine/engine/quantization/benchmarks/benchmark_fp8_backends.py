"""Native against software FP8 conversion, on every device present.

What this measures, per format, device and backend: encoding and decoding
latency separated into cold start and steady state, the payload's memory
overhead, peak runtime memory during the encode, and the reconstruction
error. Each row also carries whether the bytes produced matched the CPU's
native conversion, so a fast row that encodes incorrectly cannot be read as
a good result.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .benchmarks.benchmark_fp8_backends --profile standard

How to read the latency columns
-------------------------------
A software row is doing arithmetic the native row delegates to a kernel, so
a slower software row is the expected outcome and not a defect. The reason
to measure it is to know the size of the cost on the device that has no
kernel, where the alternative is not having the format at all.

Nothing here measures inference. These are conversion kernels over a weight
tensor; a faster encode does not make a model run faster, and none of these
formats is executed in. The engine reconstructs an FP8 payload to float32
before using it.
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    ErrorMetrics,
    MemoryMetrics,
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
from custom_lllm_infereence_engine.engine.quantization.fp8 import (
    FP8_FORMATS,
    Fp8Codec,
    raw_bytes,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp8 import (
    FP8Quantizer,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    LatencyProfiler,
    seed_everything,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.memory import (
    MemoryProfiler,
)

NATIVE = "native"
SOFTWARE = "software"

DEFAULT_SEED = 42

DEFAULT_SHAPE = (1024, 1024)


def available_devices(requested: str | None) -> list[torch.device]:

    if requested:
        return [torch.device(requested)]

    devices = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    return devices


@torch.no_grad()
def reference_codes(values: torch.Tensor, codec: Fp8Codec) -> torch.Tensor:
    """The CPU's own conversion, as bytes, or None if it has no kernel."""

    cpu = torch.device("cpu")

    if not codec.native.is_available(cpu):
        return None

    return raw_bytes(codec.native.encode(values.cpu()))


@torch.no_grad()
def run_case(
    precision,
    backend_name,
    device,
    weights,
    profiler,
    memory_profiler,
) -> dict:
    """One (format, backend, device) cell."""

    codec = Fp8Codec(precision)

    backend = codec.native if backend_name == NATIVE else codec.software

    row = {
        "case": f"{precision.value}/{backend_name}/{device.type}",
        "precision": precision.value,
        "backend": backend_name,
        "device": str(device),
        "weights": weights.numel(),
    }

    unavailable = backend.unavailable_reason(device)

    if unavailable is not None:
        return {**row, "unavailable": unavailable}

    source = weights.to(device)

    encode_statistics = profiler.profile(
        lambda: backend.encode(source),
        name=f"encode_{backend_name}",
        device=device,
        items=source.numel(),
        payload_bytes=source.numel() * source.element_size(),
    )

    payload = backend.encode(source)

    decode_statistics = profiler.profile(
        lambda: backend.decode(payload),
        name=f"decode_{backend_name}",
        device=device,
        items=source.numel(),
        payload_bytes=payload.numel() * payload.element_size(),
    )

    # Peak memory around one encode, with the payload's own size supplied so
    # the temporaries can be told from the result.
    memory_profile, held = memory_profiler.profile(
        lambda: backend.encode(source),
        device=device,
        payload_bytes=payload.numel() * payload.element_size(),
    )

    del held

    reconstructed = backend.decode(payload)

    error = ErrorMetrics.compute(source.float(), reconstructed)

    quantizer = FP8Quantizer(precision)
    quantized = quantizer.quantize(source)
    memory = MemoryMetrics.from_quantized(quantized)

    reference = reference_codes(weights, codec)

    matches_native = None

    if reference is not None:
        matches_native = bool(
            torch.equal(raw_bytes(payload).cpu(), reference)
        )

    return {
        **row,
        "payload_dtype": str(payload.dtype),
        "encode_cold_start_ms": encode_statistics.cold_start_ms,
        "encode_median_ms": encode_statistics.median_ms,
        "encode_p99_ms": encode_statistics.p99_ms,
        "encode_cold_start_overhead_ms": (
            encode_statistics.cold_start_overhead_ms
        ),
        "encode_is_steady": encode_statistics.is_steady,
        "encode_weights_per_second": encode_statistics.items_per_second,
        "decode_cold_start_ms": decode_statistics.cold_start_ms,
        "decode_median_ms": decode_statistics.median_ms,
        "decode_p99_ms": decode_statistics.p99_ms,
        "bits_per_weight": memory.effective_bits_per_weight,
        "compression_ratio": memory.compression_ratio,
        "payload_bytes": memory.quantized_data_memory_bytes,
        "metadata_bytes": memory.total_metadata_memory_bytes,
        "peak_backend": memory_profile.backend.value,
        "peak_increase_bytes": memory_profile.peak_increase_bytes,
        "peak_is_measured": memory_profile.peak_is_measured,
        "peak_methodology": memory_profile.methodology,
        "estimated_temporary_bytes": (
            memory_profile.estimated_temporary_bytes
        ),
        "mae": error.mean_absolute_error,
        "max_error": error.max_absolute_error,
        "rmse": error.root_mean_squared_error,
        "relative_l2_percentage": error.relative_l2_error_percentage,
        "cosine_similarity": error.cosine_similarity,
        "matches_cpu_native_bytes": matches_native,
    }


def run(profile, devices, seed: int = DEFAULT_SEED) -> BenchmarkReport:

    generator = seed_everything(seed)

    shape = profile.synthetic_shapes[0] if profile.synthetic_shapes else DEFAULT_SHAPE

    weights = torch.randn(shape, generator=generator) * 10

    profiler = LatencyProfiler(
        warmup_iterations=profile.warmup_iterations,
        iterations=profile.measured_iterations,
    )

    memory_profiler = MemoryProfiler()

    report = BenchmarkReport(
        name="fp8_backends",
        profile=profile.name.value,
        seed=seed,
        settings={
            "shape": list(shape),
            "source_dtype": str(weights.dtype),
            "warmup_iterations": profile.warmup_iterations,
            "measured_iterations": profile.measured_iterations,
            "devices": [str(device) for device in devices],
            "comparison": (
                "encoded bytes compared against this build's native CPU "
                "conversion; equality is exact, not approximate"
            ),
            "caveat": (
                "conversion latency only; no FP8 arithmetic is performed and "
                "no inference is measured"
            ),
        },
    )

    for precision in FP8_FORMATS:

        for device in devices:

            for backend_name in (NATIVE, SOFTWARE):

                try:
                    row = run_case(
                        precision,
                        backend_name,
                        device,
                        weights,
                        profiler,
                        memory_profiler,
                    )

                except Exception as error:  # noqa: BLE001 - reported, not raised
                    report.add_failure(
                        error,
                        case=f"{precision.value}/{backend_name}/{device.type}",
                        precision=precision.value,
                        backend=backend_name,
                        device=str(device),
                    )
                    continue

                unavailable = row.pop("unavailable", None)

                if unavailable is not None:
                    report.add_skip(unavailable, **row)
                    continue

                if row["matches_cpu_native_bytes"] is False:
                    report.add_failure(
                        AssertionError(
                            "encoded bytes differ from the native CPU "
                            "conversion"
                        ),
                        **row,
                    )
                    continue

                report.add_pass(**row)

    return report


def print_summary(report: BenchmarkReport) -> None:

    rows = report.of_status("PASS")

    print("\nCONVERSION LATENCY (steady state; cold start separate)")
    print_table(
        rows,
        [
            ("case", "case", ""),
            ("payload_dtype", "payload", ""),
            ("encode_median_ms", "enc ms", ".4f"),
            ("encode_cold_start_ms", "enc cold", ".4f"),
            ("encode_p99_ms", "enc p99", ".4f"),
            ("decode_median_ms", "dec ms", ".4f"),
            ("decode_cold_start_ms", "dec cold", ".4f"),
            ("encode_is_steady", "steady", ""),
        ],
    )

    print("\nMEMORY (payload is logical bytes; peak is a runtime measurement)")
    print_table(
        rows,
        [
            ("case", "case", ""),
            ("bits_per_weight", "bits/w", ".3f"),
            ("compression_ratio", "ratio", ".2f"),
            ("payload_bytes", "payload B", ","),
            ("metadata_bytes", "meta B", ","),
            ("peak_increase_bytes", "peak +B", ","),
            ("peak_is_measured", "exact", ""),
            ("estimated_temporary_bytes", "temp B", ","),
        ],
    )

    print("\nRECONSTRUCTION (identical across backends by construction)")
    print_table(
        rows,
        [
            ("case", "case", ""),
            ("mae", "MAE", ".6f"),
            ("max_error", "max", ".6f"),
            ("rmse", "RMSE", ".6f"),
            ("relative_l2_percentage", "rel L2 %", ".4f"),
            ("cosine_similarity", "cosine", ".8f"),
            ("matches_cpu_native_bytes", "== native", ""),
        ],
    )

    native_versus_software(rows)


def native_versus_software(rows: list[dict]) -> None:
    """The comparison the benchmark exists for, where both ran."""

    by_key = {(row["precision"], row["device"], row["backend"]): row for row in rows}

    comparisons = []

    for (precision, device, backend), row in by_key.items():

        if backend != SOFTWARE:
            continue

        native = by_key.get((precision, device, NATIVE))

        if native is None:
            continue

        comparisons.append(
            {
                "case": f"{precision}/{device}",
                "native_ms": native["encode_median_ms"],
                "software_ms": row["encode_median_ms"],
                "slowdown": (
                    row["encode_median_ms"] / native["encode_median_ms"]
                    if native["encode_median_ms"] > 0
                    else None
                ),
                "identical_bytes": (
                    row["matches_cpu_native_bytes"]
                    and native["matches_cpu_native_bytes"]
                ),
            }
        )

    print("\nNATIVE vs SOFTWARE, where the device has both")
    print_table(
        comparisons,
        [
            ("case", "case", ""),
            ("native_ms", "native ms", ".4f"),
            ("software_ms", "software ms", ".4f"),
            ("slowdown", "x slower", ".2f"),
            ("identical_bytes", "same bytes", ""),
        ],
    )

    emulated = [
        row
        for row in rows
        if row["backend"] == SOFTWARE
        and (row["precision"], row["device"], NATIVE)
        not in by_key
    ]

    if emulated:
        print(
            "\nSOFTWARE ONLY: no native kernel on this device, so there is "
            "nothing to compare against locally. Bytes were checked against "
            "the CPU's native conversion instead."
        )
        print_table(
            emulated,
            [
                ("case", "case", ""),
                ("encode_median_ms", "enc ms", ".4f"),
                ("decode_median_ms", "dec ms", ".4f"),
                ("matches_cpu_native_bytes", "== cpu native", ""),
            ],
        )


def parse_arguments(argv):

    parser = argparse.ArgumentParser(
        description="Benchmark native against software FP8 conversion",
    )

    parser.add_argument("--profile", default="standard")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--json", default=None)
    parser.add_argument("--csv", default=None)

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    profile = get_profile(arguments.profile)

    devices = available_devices(arguments.device)

    QuantizationCapabilities.clear_cache()

    print("#" * 118)
    print(
        f"FP8 NATIVE vs SOFTWARE CONVERSION | profile {profile.name.value} | "
        f"devices {', '.join(str(device) for device in devices)}"
    )
    print(
        "conversion only: no FP8 arithmetic and no inference is measured here"
    )
    print("#" * 118)

    report = run(profile, devices, arguments.seed)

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
