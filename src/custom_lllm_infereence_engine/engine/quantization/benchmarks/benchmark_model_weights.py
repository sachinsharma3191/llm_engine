"""Q10.10: quantizing the weights of a real model.

Loads a model through the existing ModelLoader, discovers its structure
rather than assuming it, and reports error, storage, latency and peak memory
for each selected weight tensor.

Nothing here knows the model's dimensions. Layer count, projection names and
shapes all come from the loaded module, so pointing it at a different causal
LM works without edits.

The original weights are never modified: every tensor is read, quantized into
a new payload, and reconstructed into a new tensor.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .benchmarks.benchmark_model_weights --profile smoke

Downloading the model is outside every timed region, and this module is not
part of the default unit test suite.
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.model_weights import (
    ComponentType,
    describe_model,
    filter_descriptors,
    layer_indices,
    parameter_totals,
    select_layers,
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
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.memory import (
    MemoryProfiler,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_SOURCE_PRECISION = PrecisionType.FP16

WEIGHT_PERCENTILES = (0.1, 1.0, 25.0, 50.0, 75.0, 99.0, 99.9)


def weight_statistics(tensor: torch.Tensor) -> dict:
    """Shape of the distribution, for reading alongside the error."""

    flat = tensor.detach().float().reshape(-1)

    quantiles = torch.tensor(
        [rank / 100 for rank in WEIGHT_PERCENTILES], device=flat.device
    )

    values = torch.quantile(flat, quantiles)

    statistics = {
        "minimum": flat.min().item(),
        "maximum": flat.max().item(),
        "mean": flat.mean().item(),
        "standard_deviation": flat.std().item() if flat.numel() > 1 else 0.0,
    }

    statistics.update(
        {
            f"p{rank:g}": value.item()
            for rank, value in zip(WEIGHT_PERCENTILES, values)
        }
    )

    return statistics


@torch.no_grad()
def run_case(descriptor, tensor, precision, label, config, device, profile):
    """One (weight, format, granularity) cell."""

    quantizer = QuantizerRegistry.get(precision, config)

    latency = LatencyProfiler(
        warmup_iterations=profile.warmup_iterations,
        iterations=profile.measured_iterations,
    )

    quantization, dequantization = latency.profile_quantization(
        quantizer, tensor
    )

    memory_profiler = MemoryProfiler()

    quantized_holder = {}

    def encode():
        quantized_holder["value"] = quantizer.quantize(tensor)
        return quantized_holder["value"]

    memory, _result = memory_profiler.profile(encode, device)

    quantized = quantized_holder["value"]
    reconstructed = quantizer.dequantize(quantized)

    analysis = QuantizationAnalyzer.analyze(
        tensor, quantized, reconstructed=reconstructed
    )

    error = analysis.error
    storage = analysis.memory

    row = {
        "case": f"{descriptor.name}/{precision.value}/{label}",
        "name": descriptor.name,
        "layer_index": descriptor.layer_index,
        "component": descriptor.component.value,
        "shape": "x".join(str(size) for size in descriptor.shape),
        "source_dtype": str(descriptor.dtype),
        "parameters": descriptor.number_of_parameters,
        "precision": precision.value,
        "granularity": label,
        "group_size": (
            config.group_size
            if config.granularity.value == "per_group"
            else None
        ),
        "scale_dtype": str(config.scale_dtype),
        "device": str(device),
        "payload_bytes": storage.quantized_data_memory_bytes,
        "metadata_bytes": storage.total_metadata_memory_bytes,
        "padding_elements": storage.padding_elements,
        "total_bytes": storage.total_quantized_memory_bytes,
        "compression_ratio": storage.compression_ratio,
        "memory_reduction_percentage": storage.memory_reduction_percentage,
        "bits_per_weight": storage.effective_bits_per_weight,
        "mae": error.mean_absolute_error,
        "max_error": error.max_absolute_error,
        "rmse": error.root_mean_squared_error,
        "relative_l2_percentage": error.relative_l2_error_percentage,
        "cosine_similarity": error.cosine_similarity,
        "quantization_ms": quantization.median_ms,
        "dequantization_ms": dequantization.median_ms,
        "quantization_p99_ms": quantization.p99_ms,
        "peak_memory_bytes": memory.peak_bytes,
        "peak_memory_increase_bytes": memory.peak_increase_bytes,
        "memory_backend": memory.backend.value,
        "peak_is_measured": memory.peak_is_measured,
    }

    row.update({f"weight_{k}": v for k, v in weight_statistics(tensor).items()})

    # Release before the next case so peaks stay comparable.
    del quantized, reconstructed, quantized_holder

    return row


def run(model, profile, device, seed, model_id):

    descriptors = describe_model(model)
    parameters = dict(model.named_parameters(remove_duplicate=False))

    layers = select_layers(descriptors, profile.layer_selection)

    selected = filter_descriptors(descriptors, layers=layers)

    totals = parameter_totals(descriptors)

    report = BenchmarkReport(
        name="q10.10-model-weights",
        profile=profile.name.value,
        seed=seed,
        settings={
            "layer_selection": profile.layer_selection,
            "selected_layers": layers,
            "warmup_iterations": profile.warmup_iterations,
            "measured_iterations": profile.measured_iterations,
            "device": str(device),
        },
        model={
            "model_id": model_id,
            "transformer_layers": len(layer_indices(descriptors)),
            "tensors_total": len(descriptors),
            "tensors_selected": len(selected),
            **totals,
            "components": sorted(
                {descriptor.component.value for descriptor in descriptors}
            ),
            "tied_names": [
                descriptor.name
                for descriptor in descriptors
                if descriptor.is_tied
            ],
        },
    )

    for descriptor in selected:

        tensor = parameters[descriptor.name].data

        for precision in profile.precisions:

            reason = QuantizationCapabilities.get_unsupported_reason(
                precision, device
            )

            for label, config in profile.granularities:

                identifier = {
                    "case": f"{descriptor.name}/{precision.value}/{label}",
                    "name": descriptor.name,
                    "component": descriptor.component.value,
                    "layer_index": descriptor.layer_index,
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
                            descriptor,
                            tensor,
                            precision,
                            label,
                            config,
                            device,
                            profile,
                        )
                    )

                except Exception as error:
                    report.add_failure(error, **identifier)

    return report


def print_discovery(report):

    model = report.model

    print("\n" + "=" * 120)
    print(f"MODEL: {model['model_id']}")
    print("=" * 120)
    print(f"  transformer layers      {model['transformer_layers']}")
    print(f"  parameter tensors       {model['tensors_total']}")
    print(f"  selected for benchmark  {model['tensors_selected']}")
    print(
        f"  parameters (with tied)  {model['parameters_including_tied']:,}"
    )
    print(f"  unique parameters       {model['unique_parameters']:,}")
    print(f"  unique weight bytes     {model['unique_bytes']:,}")
    print(f"  tied tensors            {model['tied_tensors']}", end="")
    print(f" {model['tied_names']}" if model["tied_names"] else "")
    print(f"  components found        {', '.join(model['components'])}")


def print_comparisons(report):

    passing = report.of_status("PASS")

    if not passing:
        return

    columns = [
        ("case", "case", ""),
        ("shape", "shape", ""),
        ("bits_per_weight", "bits/w", ".3f"),
        ("compression_ratio", "ratio", ".2f"),
        ("relative_l2_percentage", "rel L2 %", ".5f"),
        ("cosine_similarity", "cosine", ".6f"),
        ("quantization_ms", "quant ms", ".4f"),
        ("dequantization_ms", "deq ms", ".4f"),
        ("peak_memory_increase_bytes", "peak +B", ","),
    ]

    print("\n" + "=" * 120)
    print("PER-WEIGHT RESULTS")
    print("=" * 120)
    print_table(passing, columns)

    print("\n" + "=" * 120)
    print("BY COMPONENT (mean relative L2 across the selected weights)")
    print("=" * 120)

    grouped: dict[tuple[str, str, str], list[float]] = {}

    for row in passing:
        key = (row["component"], row["precision"], row["granularity"])
        grouped.setdefault(key, []).append(row["relative_l2_percentage"])

    summary = [
        {
            "component": component,
            "precision": precision,
            "granularity": granularity,
            "mean_relative_l2": sum(values) / len(values),
            "weights": len(values),
        }
        for (component, precision, granularity), values in grouped.items()
    ]

    print_table(
        sorted(summary, key=lambda item: item["mean_relative_l2"]),
        [
            ("component", "component", ""),
            ("precision", "precision", ""),
            ("granularity", "granularity", ""),
            ("weights", "weights", ""),
            ("mean_relative_l2", "mean rel L2 %", ".5f"),
        ],
    )


def parse_arguments(argv):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--profile", default="smoke")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--source-precision",
        default=DEFAULT_SOURCE_PRECISION.value,
        help="precision the weights are loaded in",
    )
    parser.add_argument("--layers", default=None, help="override the profile")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="discover and describe the weights without quantizing",
    )

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    profile = get_profile(arguments.profile)

    if arguments.layers:
        selection = (
            [int(part) for part in arguments.layers.split(",")]
            if arguments.layers[0].isdigit()
            else arguments.layers
        )
        profile = type(profile)(
            **{**profile.__dict__, "layer_selection": selection}
        )

    device = (
        torch.device(arguments.device)
        if arguments.device
        else DeviceManager.detect_device()
    )

    source_precision = PrecisionType(arguments.source_precision)

    print("#" * 120)
    print(
        f"Q10.10 MODEL WEIGHT BENCHMARK | profile {profile.name.value} | "
        f"{device} | source {source_precision.value}"
    )
    print("#" * 120)

    reason = QuantizationCapabilities.get_unsupported_reason(
        source_precision, device
    )

    if reason is not None:
        # Explicit rather than a silent move to the CPU.
        raise SystemExit(
            f"Cannot load in {source_precision.value} on {device}: {reason}"
        )

    print(f"\nLoading {arguments.model} (outside every timed region)...")

    loaded = ModelLoader.load(arguments.model, device, source_precision)

    print(
        f"Loaded {loaded.parameter_count:,} parameters in "
        f"{loaded.loading_time_seconds:.2f}s"
    )

    report = run(loaded.model, profile, device, arguments.seed, arguments.model)

    print_discovery(report)

    if not arguments.list_only:
        print_comparisons(report)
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
