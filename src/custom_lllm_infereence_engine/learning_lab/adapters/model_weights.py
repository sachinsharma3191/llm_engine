"""Real model weights, discovered rather than assumed.

Reuses the engine's ``model_weights`` module — ``describe_model``,
``classify``, ``select_layers``, ``parameter_totals`` — so the component
taxonomy, the tied-weight handling and the layer selection are the
benchmark's.

Nothing here downloads anything. The module answers architectural questions
from a ``ModelConfig`` alone, which is a small JSON file, and only touches
weights when a caller explicitly asks for a load. That boundary is deliberate:
the application must start without fetching a gigabyte.
"""

import torch

from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfig,
    ModelConfigLoader,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.model_weights import (
    DEFAULT_UNQUANTIZED_COMPONENTS,
    NORMALIZATION_COMPONENTS,
    PROJECTION_COMPONENTS,
    ComponentType,
    classify,
    describe_model,
    filter_descriptors,
    layer_index_of,
    layer_indices,
    parameter_totals,
    select_layers,
)
from custom_lllm_infereence_engine.learning_lab.adapters import numbers

# The model the curriculum uses. Named, not loaded.
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B"


def components() -> list[dict]:
    """The component taxonomy, as the engine defines it."""

    return [
        {
            "component": member.value,
            "is_projection": member.is_projection,
            "is_normalization": member.is_normalization,
            "quantized_by_default": (
                member not in DEFAULT_UNQUANTIZED_COMPONENTS
            ),
        }
        for member in ComponentType
    ]


def default_policy() -> dict:
    """Which components a default quantization run leaves alone, and why."""

    return {
        "quantized": sorted(
            member.value
            for member in ComponentType
            if member not in DEFAULT_UNQUANTIZED_COMPONENTS
        ),
        "left_alone": sorted(
            member.value for member in DEFAULT_UNQUANTIZED_COMPONENTS
        ),
        "reasoning": {
            "normalization": "Tiny and numerically sensitive. Quantizing a "
            "LayerNorm scale saves almost nothing and can shift every "
            "activation that follows it.",
            "bias": "Vectors, so there is no channel axis to scale along, "
            "and they are a rounding error in the parameter count.",
            "embedding_and_head": "Often tied, and they dominate the "
            "parameter count without being the matmul weights inference "
            "spends its time in.",
            "shape": "A quantizer needs at least two dimensions to have a "
            "channel axis, so 1-D parameters are excluded regardless of "
            "component.",
        },
        "source": (
            "engine.quantization.benchmarks.model_weights."
            "DEFAULT_UNQUANTIZED_COMPONENTS"
        ),
    }


def classify_name(name: str) -> dict:
    """What the engine makes of one parameter name.

    Useful on its own: the classification is by naming convention, so a
    lesson can show why ``model.layers.3.self_attn.q_proj.weight`` is an
    attention query and ``model.norm.weight`` is the final norm.
    """

    component = classify(name)

    return {
        "name": name,
        "component": component.value,
        "layer_index": layer_index_of(name),
        "is_projection": component.is_projection,
        "is_normalization": component.is_normalization,
        "quantized_by_default": (
            component not in DEFAULT_UNQUANTIZED_COMPONENTS
        ),
        "explanation": (
            f"Matched by naming convention, which is how the engine "
            f"classifies without knowing any particular architecture. "
            f"Anything unrecognised becomes "
            f"{ComponentType.OTHER.value} rather than being dropped."
        ),
    }


# ---------------------------------------------------------------------------
# From a config alone, with no weights
# ---------------------------------------------------------------------------

def architecture_from_config(config: ModelConfig) -> dict:
    """Everything derivable from a config file: no weights needed.

    A config is a few hundred bytes of JSON, so this is free. It answers the
    architectural questions — attention shape, GQA grouping, where the
    parameters are — that would otherwise seem to need the weights.
    """

    per_layer = _parameters_per_layer(config)

    embedding = config.vocab_size * config.hidden_size

    head = 0 if config.tie_word_embeddings else embedding

    trunk = per_layer["total"] * config.num_hidden_layers

    return {
        "model_id": config.model_id,
        "model_type": config.model_type,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": numbers.optional(config.rope_theta),
        "has_rope_theta": config.has_rope_theta,
        "tie_word_embeddings": config.tie_word_embeddings,
        "attention": {
            "shape": (
                "MHA"
                if config.is_mha
                else "MQA"
                if config.is_mqa
                else "GQA"
            ),
            "is_mha": config.is_mha,
            "is_gqa": config.is_gqa,
            "is_mqa": config.is_mqa,
            "gqa_group_size": config.gqa_group_size,
            "explanation": (
                f"{config.num_attention_heads} query heads share "
                f"{config.num_key_value_heads} key/value heads, so each "
                f"key/value head serves {config.gqa_group_size} query "
                f"heads. That ratio is what shrinks the KV cache: it holds "
                f"{config.num_key_value_heads} heads' worth per token "
                f"instead of {config.num_attention_heads}."
            ),
        },
        "parameters": {
            "per_layer": per_layer,
            "trunk": trunk,
            "embedding": embedding,
            "language_model_head": head,
            "estimated_total": trunk + embedding + head,
            "note": (
                "Derived from the config's dimensions, not counted from "
                "weights. Biases and norms are omitted, so this is close to "
                "but not exactly the loaded figure."
                + (
                    " The head is tied to the embedding, so it is counted "
                    "once."
                    if config.tie_word_embeddings
                    else ""
                )
            ),
        },
        "source": "engine.model.config.ModelConfig",
    }


def _parameters_per_layer(config: ModelConfig) -> dict:
    """Projection sizes for one transformer layer, from the config."""

    query = config.num_attention_heads * config.head_dim * config.hidden_size

    key_value = (
        config.num_key_value_heads * config.head_dim * config.hidden_size
    )

    output = config.num_attention_heads * config.head_dim * config.hidden_size

    gate = config.hidden_size * config.intermediate_size

    return {
        "attention_query": query,
        "attention_key": key_value,
        "attention_value": key_value,
        "attention_output": output,
        "mlp_gate": gate,
        "mlp_up": gate,
        "mlp_down": gate,
        "total": query + 2 * key_value + output + 3 * gate,
    }


def config_from_dict(model_id: str, payload: dict) -> ModelConfig:
    """Build a config from a supplied dictionary, with no network access."""

    return ModelConfigLoader.from_dict(model_id, payload)


def supported_model_types() -> list[str]:
    return sorted(ModelConfigLoader.SUPPORTED_MODEL_TYPES)


# ---------------------------------------------------------------------------
# With weights, when a caller asks
# ---------------------------------------------------------------------------

def describe_weights(model: torch.nn.Module) -> dict:
    """Discover a loaded model's parameters, counting tied storage once."""

    descriptors = describe_model(model)

    totals = parameter_totals(descriptors)

    by_component: dict[str, dict] = {}

    for descriptor in descriptors:

        entry = by_component.setdefault(
            descriptor.component.value,
            {"count": 0, "parameters": 0, "tied": 0},
        )

        entry["count"] += 1
        entry["parameters"] += descriptor.number_of_parameters

        if descriptor.is_tied:
            entry["tied"] += 1

    quantizable = filter_descriptors(descriptors, quantizable_only=True)

    return {
        "tensor_count": len(descriptors),
        "layers": layer_indices(descriptors),
        "layer_count": len(layer_indices(descriptors)),
        "totals": {
            "parameters_including_tied": totals["parameters_including_tied"],
            "unique_parameters": totals["unique_parameters"],
            "unique_bytes": totals["unique_bytes"],
            "tied_tensors": totals["tied_tensors"],
            "note": (
                "A tied weight is one tensor under two names. It is listed "
                "under both and counted once, so the two parameter figures "
                "differ by exactly the tied size."
            ),
        },
        "by_component": by_component,
        "quantizable_by_default": {
            "tensor_count": len(quantizable),
            "parameters": sum(
                descriptor.number_of_parameters
                for descriptor in quantizable
            ),
            "percentage_of_unique": numbers.number(
                sum(
                    descriptor.number_of_parameters
                    for descriptor in quantizable
                )
                / totals["unique_parameters"]
                * 100
                if totals["unique_parameters"]
                else 0.0
            ).as_dict(),
        },
        "tied": [
            {"name": descriptor.name, "tied_to": descriptor.tied_to}
            for descriptor in descriptors
            if descriptor.is_tied
        ],
        "source": (
            "engine.quantization.benchmarks.model_weights.describe_model"
        ),
    }


def weight_table(model: torch.nn.Module, layers=None) -> dict:
    """One row per parameter tensor, optionally narrowed to some layers."""

    descriptors = describe_model(model)

    selected = (
        select_layers(descriptors, layers) if layers is not None else None
    )

    rows = filter_descriptors(
        descriptors, layers=selected, quantizable_only=False
    )

    return {
        "selected_layers": selected,
        "available_layers": layer_indices(descriptors),
        "rows": [descriptor.as_dict() for descriptor in rows],
        "selection_options": [
            "first",
            "middle",
            "last",
            "ends",
            "all",
            "an explicit list of indices",
        ],
    }
