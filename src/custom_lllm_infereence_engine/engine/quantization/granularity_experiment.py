"""A small, readable demonstration of what quantization granularity does.

The weights are chosen to make the effect visible: three channels two orders
of magnitude apart. A single per-tensor scale has to span 0.1 to 40, so the
smallest channel is left with almost no resolution; a per-channel scale gives
each row its own range.

Error and memory figures come from the shared analysis package, so the numbers
printed here are the same ones the benchmarks and the manager report.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .granularity_experiment
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int8 import (
    INT8Quantizer,
)

WEIGHTS = torch.tensor(
    [
        [0.1, 0.2, 0.3, 0.4],
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
    ],
    dtype=torch.float32,
)

CONFIGS = [
    QuantizationConfig(
        granularity=QuantizationGranularity.PER_TENSOR,
    ),
    QuantizationConfig(
        granularity=QuantizationGranularity.PER_CHANNEL,
    ),
    QuantizationConfig(
        granularity=QuantizationGranularity.PER_GROUP,
        group_size=2,
    ),
]


@torch.no_grad()
def demonstrate(weights, config):
    """Quantize once, then report what it cost."""

    # The config belongs to the quantizer, not to the call.
    quantizer = INT8Quantizer(config)

    quantized = quantizer.quantize(weights)

    restored = quantizer.dequantize(quantized)

    # Reuse the reconstruction rather than decoding a second time.
    report = QuantizationAnalyzer.analyze(
        weights,
        quantized,
        reconstructed=restored,
    )

    print("\n" + "=" * 68)

    print("Granularity:", config.granularity.value)

    if config.granularity is QuantizationGranularity.PER_GROUP:
        print("Group size:", config.group_size)

    print("\nEncoded values:")
    print(quantized.data)

    print("\nScales:")
    print(quantized.scale)

    print("\nReconstructed weights:")
    print(restored)

    error = report.error
    memory = report.memory

    print(f"\nGroups:                 {memory.number_of_groups}")
    print(f"Padding elements:       {memory.padding_elements}")

    print(f"\nMean absolute error:    {error.mean_absolute_error:.8f}")
    print(f"Maximum absolute error: {error.max_absolute_error:.8f}")
    print(f"Mean squared error:     {error.mean_squared_error:.8f}")
    print(f"Root mean squared:      {error.root_mean_squared_error:.8f}")
    print(f"Relative L2 error:      {error.relative_l2_error_percentage:.5f} %")
    print(f"Cosine similarity:      {error.cosine_similarity:.8f}")

    print(f"\nEncoded bytes:          {memory.quantized_data_memory_bytes}")
    print(f"Metadata bytes:         {memory.total_metadata_memory_bytes}")
    print(f"Total bytes:            {memory.total_quantized_memory_bytes}")
    print(f"Original bytes:         {memory.original_memory_bytes}")
    print(f"Compression ratio:      {memory.compression_ratio:.4f}x")
    print(f"Effective bits/weight:  {memory.effective_bits_per_weight:.3f}")
    print(f"Metadata overhead:      {memory.metadata_overhead_percentage:.2f} %")

    assert restored.shape == weights.shape

    return report


def main():

    print("Original weights (three channels, two orders of magnitude apart):")
    print(WEIGHTS)

    reports = [demonstrate(WEIGHTS, config) for config in CONFIGS]

    print("\n" + "=" * 68)
    print("SUMMARY")
    print("=" * 68)

    print(
        f"{'granularity':<14}{'rel L2 %':>11}{'cosine':>12}"
        f"{'bits/weight':>13}{'meta %':>9}"
    )
    print("-" * 68)

    for config, report in zip(CONFIGS, reports):
        print(
            f"{config.granularity.value:<14}"
            f"{report.error.relative_l2_error_percentage:>11.5f}"
            f"{report.error.cosine_similarity:>12.8f}"
            f"{report.memory.effective_bits_per_weight:>13.3f}"
            f"{report.memory.metadata_overhead_percentage:>9.2f}"
        )

    best = min(reports, key=lambda item: item.error.relative_l2_error)

    print(
        f"\nLowest reconstruction error: "
        f"{best.quantization_granularity}"
        + (f" (group {best.group_size})" if best.group_size else "")
    )


if __name__ == "__main__":
    main()
