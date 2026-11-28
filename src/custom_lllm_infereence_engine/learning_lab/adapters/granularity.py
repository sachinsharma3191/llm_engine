"""Quantization granularity, with the grouping made visible.

Reuses ``GranularityManager`` for the layout and ``ScalingManager`` for the
scales, so the group boundaries, the padding and the scale count shown here
are the ones the engine actually uses. What this adds is a per-group view: a
lesson needs to see *which* weights shared a scale and what that scale was,
which the engine computes and then keeps inside a tensor.

The subject in one sentence: a scale is decided by the largest magnitude in
whatever region shares it, so the question is how small you can afford to
make those regions.
"""

import torch

from custom_lllm_infereence_engine.engine.quantization.analysis import (
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.chunked import (
    ChunkedQuantization,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityManager,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers

GRANULARITIES = tuple(QuantizationGranularity)

SCALE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def available_granularities() -> list[dict]:
    """The three granularities, and what each costs."""

    return [
        {
            "granularity": QuantizationGranularity.PER_TENSOR.value,
            "label": "Per-tensor",
            "scales": "one for the whole tensor",
            "metadata": "negligible",
            "weakness": (
                "A single outlier anywhere sets the scale for every weight. "
                "The cheapest option and the most fragile."
            ),
        },
        {
            "granularity": QuantizationGranularity.PER_CHANNEL.value,
            "label": "Per-channel",
            "scales": "one per channel along the configured axis",
            "metadata": "one scale per channel",
            "weakness": (
                "Contains an outlier to its own channel. A channel that is "
                "internally varied still suffers."
            ),
        },
        {
            "granularity": QuantizationGranularity.PER_GROUP.value,
            "label": "Group-wise",
            "scales": "one per fixed-size group within each channel",
            "metadata": "one scale per group, which can be substantial",
            "weakness": (
                "The best accuracy per bit, until the scales themselves "
                "dominate the payload. At group 32 in INT4 the metadata is "
                "20% of the total."
            ),
        },
    ]


def build_config(
    granularity: str,
    group_size: int = 128,
    channel_axis: int = 0,
    scale_dtype: str = "float32",
) -> QuantizationConfig:
    """Validate a granularity request and build the engine's config."""

    try:
        resolved = QuantizationGranularity(granularity)

    except ValueError:
        raise ValueError(
            f"Unknown granularity {granularity!r}; choose from "
            f"{', '.join(member.value for member in GRANULARITIES)}"
        ) from None

    limits.validate_group_size(group_size)

    if scale_dtype not in SCALE_DTYPES:
        raise ValueError(
            f"Unknown scale dtype {scale_dtype!r}; choose from "
            f"{', '.join(SCALE_DTYPES)}"
        )

    return QuantizationConfig(
        granularity=resolved,
        group_size=group_size,
        channel_axis=channel_axis,
        scale_dtype=SCALE_DTYPES[scale_dtype],
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def describe_layout(
    weights: torch.Tensor,
    config: QuantizationConfig,
) -> dict:
    """How the engine carves this tensor up under this config."""

    _grouped, layout = GranularityManager.prepare(
        weights.detach().float(), config
    )

    padding = layout.total_padding

    return {
        "granularity": layout.granularity.value,
        "original_shape": list(layout.original_shape),
        "transformed_shape": list(layout.transformed_shape),
        "channel_axis": layout.channel_axis,
        "channels": layout.channels,
        "elements_per_channel": layout.elements_per_channel,
        "groups_per_channel": layout.groups_per_channel,
        "elements_per_group": layout.elements_per_group,
        "num_groups": layout.num_groups,
        "padding_per_channel": layout.padding_per_channel,
        "total_padding": padding,
        "original_elements": layout.original_numel,
        "padded_elements": layout.padded_numel,
        "padding_explanation": (
            f"The channel width {layout.elements_per_channel} does not "
            f"divide the group size {layout.elements_per_group}, so each "
            f"channel is zero-padded by {layout.padding_per_channel} "
            f"elements — {padding} in total. Those elements are counted in "
            f"the payload because they occupy codes, so bits-per-weight "
            f"rises even though no real weight was added."
            if padding
            else (
                f"The channel width {layout.elements_per_channel} divides "
                f"the group size {layout.elements_per_group} exactly, so "
                f"there is no padding."
            )
        ),
        "source": "engine.quantization.granularity.GranularityManager.prepare",
    }


def group_view(
    weights: torch.Tensor,
    precision,
    config: QuantizationConfig,
    max_groups: int = 64,
) -> dict:
    """Per-group detail: which weights shared a scale, and what it was.

    The view that makes granularity concrete. Each row is one group, with its
    own absolute maximum, its scale, and the error its members suffered — so
    a group containing an outlier can be seen to have hurt its neighbours.
    """

    limits.validate_detail_request(min(weights.numel(), limits.MAX_DETAIL_ELEMENTS))

    quantizer = QuantizerRegistry.get(precision, config)

    quantized = quantizer.quantize(weights)

    reconstructed = quantizer.dequantize(quantized)

    grouped, layout = GranularityManager.prepare(
        weights.detach().float(), config
    )

    reconstructed_grouped, _ = GranularityManager.prepare(
        reconstructed.detach().float(), config
    )

    scales = quantized.scale.detach().float().reshape(-1)

    zero_points = (
        quantized.zero_point.detach().float().reshape(-1)
        if quantized.zero_point is not None
        else None
    )

    rows = []

    shown = min(layout.num_groups, max_groups)

    for index in range(shown):

        members = grouped[index]
        decoded = reconstructed_grouped[index]

        error = (members - decoded).abs()

        rows.append(
            {
                "group": index,
                "channel": (
                    index // layout.groups_per_channel
                    if layout.groups_per_channel
                    else 0
                ),
                "elements": members.numel(),
                "absolute_maximum": numbers.number(
                    members.abs().max()
                ).as_dict(),
                "scale": numbers.number(scales[index]).as_dict(),
                "zero_point": (
                    int(zero_points[index].item())
                    if zero_points is not None
                    else None
                ),
                "max_error": numbers.number(error.max()).as_dict(),
                "mean_error": numbers.number(error.mean()).as_dict(),
            }
        )

    scale_spread = (
        (scales.max() / scales.min()).item()
        if scales.numel() > 1 and scales.min().item() > 0
        else 1.0
    )

    return {
        "layout": describe_layout(weights, config),
        "groups_shown": shown,
        "groups_total": layout.num_groups,
        "truncated": shown < layout.num_groups,
        "rows": rows,
        "scale_statistics": {
            "count": scales.numel(),
            "minimum": numbers.number(scales.min()).as_dict(),
            "maximum": numbers.number(scales.max()).as_dict(),
            "spread": numbers.number(scale_spread).as_dict(),
            "explanation": (
                f"The largest scale is {scale_spread:.1f}x the smallest. "
                f"That ratio is the whole argument for finer granularity: a "
                f"single scale would have to be the largest one, and every "
                f"group that needed a smaller scale would lose the "
                f"difference in resolution."
                if scales.numel() > 1
                else "One scale, so there is no spread to report."
            ),
        },
        "memory": {
            "payload_bytes": quantized.data_memory_bytes,
            "metadata_bytes": quantized.metadata_memory_bytes,
            "total_bytes": quantized.total_memory_bytes,
            "original_bytes": quantized.original_memory_bytes,
            "compression_ratio": numbers.number(
                quantized.compression_ratio
            ).as_dict(),
        },
    }


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

DEFAULT_SWEEP = (
    ("per_tensor", None),
    ("per_channel", None),
    ("per_group", 256),
    ("per_group", 128),
    ("per_group", 64),
    ("per_group", 32),
)


def sweep(
    weights: torch.Tensor,
    precision,
    cases=DEFAULT_SWEEP,
    channel_axis: int = 0,
) -> dict:
    """Quantize one tensor at several granularities and tabulate the cost.

    The table the granularity lesson is built on: error falls monotonically
    as groups shrink, metadata rises, and the two cross somewhere that
    depends on the format's width.
    """

    rows = []

    for granularity, group_size in cases:

        config = build_config(
            granularity,
            group_size=group_size or 128,
            channel_axis=channel_axis,
        )

        quantizer = QuantizerRegistry.get(precision, config)

        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        label = (
            granularity
            if group_size is None
            else f"{granularity}_{group_size}"
        )

        rows.append(
            {
                "case": label,
                "granularity": granularity,
                "group_size": group_size,
                "num_groups": report.memory.number_of_groups,
                "padding_elements": report.memory.padding_elements,
                "effective_bits_per_weight": numbers.number(
                    report.memory.effective_bits_per_weight
                ).as_dict(),
                "compression_ratio": numbers.number(
                    report.memory.compression_ratio
                ).as_dict(),
                "metadata_overhead_percentage": numbers.number(
                    report.memory.metadata_overhead_percentage
                ).as_dict(),
                "relative_l2_percentage": numbers.number(
                    report.error.relative_l2_error_percentage
                ).as_dict(),
                "mean_absolute_error": numbers.number(
                    report.error.mean_absolute_error
                ).as_dict(),
                "max_absolute_error": numbers.number(
                    report.error.max_absolute_error
                ).as_dict(),
                "cosine_similarity": numbers.optional(
                    report.error.cosine_similarity
                ),
            }
        )

    baseline = rows[0]

    best = min(
        rows, key=lambda row: row["relative_l2_percentage"]["value"]
    )

    for row in rows:

        row["error_cut_against_baseline"] = numbers.number(
            baseline["relative_l2_percentage"]["value"]
            / row["relative_l2_percentage"]["value"]
            if row["relative_l2_percentage"]["value"]
            else float("inf")
        ).as_dict()

        row["extra_bits_against_baseline"] = numbers.number(
            row["effective_bits_per_weight"]["value"]
            - baseline["effective_bits_per_weight"]["value"]
        ).as_dict()

    return {
        "precision": str(precision),
        "rows": rows,
        "baseline": baseline["case"],
        "best_accuracy": best["case"],
        "observation": (
            f"Going from {baseline['case']} to {best['case']} cuts relative "
            f"L2 error from "
            f"{baseline['relative_l2_percentage']['value']:.3f}% to "
            f"{best['relative_l2_percentage']['value']:.3f}%, a factor of "
            f"{baseline['relative_l2_percentage']['value'] / best['relative_l2_percentage']['value']:.2f}, "
            f"and costs "
            f"{best['effective_bits_per_weight']['value'] - baseline['effective_bits_per_weight']['value']:.3f} "
            f"extra bits per weight."
        ),
    }


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunking(
    weights: torch.Tensor,
    precision,
    config: QuantizationConfig,
    chunk_channels: int = 64,
) -> dict:
    """Whether this config can be quantized a few channels at a time.

    Reuses the engine's ``ChunkedQuantization``, including its refusal of
    per-tensor and its bit-exactness check. The refusal is the lesson: a
    per-tensor scale spans the whole tensor, so computing one per chunk would
    be a different numerical method under the same name.
    """

    reason = ChunkedQuantization.rejection_reason(config)

    result = {
        "granularity": config.granularity.value,
        "chunk_channels": chunk_channels,
        "supported": ChunkedQuantization.supports(config),
        "rejection_reason": reason,
        "source": "engine.quantization.chunked.ChunkedQuantization",
    }

    if reason is not None:

        result["explanation"] = (
            "Rejected rather than approximated. Note this is a limitation of "
            "the implementation, not a mathematical impossibility: a "
            "two-pass version could find the global maximum in one streaming "
            "pass and encode with that single scale in a second, giving a "
            "bit-identical result at the cost of reading the weights twice. "
            "The engine does not implement that."
        )

        return result

    quantizer = QuantizerRegistry.get(precision, config)

    chunked = ChunkedQuantization.quantize(
        quantizer, weights, chunk_channels
    )

    equivalent = ChunkedQuantization.is_equivalent(
        quantizer, weights, chunk_channels
    )

    result.update(
        {
            "num_chunks": chunked.num_chunks,
            "num_groups": chunked.num_groups,
            "payload_bytes": chunked.data_memory_bytes,
            "metadata_bytes": chunked.metadata_memory_bytes,
            "compression_ratio": numbers.number(
                chunked.compression_ratio
            ).as_dict(),
            "bit_identical_to_whole_tensor": equivalent,
            "explanation": (
                f"Split into {chunked.num_chunks} chunks of up to "
                f"{chunk_channels} channels. Because per-channel and "
                f"per-group scales are local to a channel and chunks never "
                f"split one, every scale, zero point and code is identical "
                f"to the whole-tensor result — which the engine asserts "
                f"rather than assumes, and which came back "
                f"{equivalent}."
            ),
        }
    )

    return result
