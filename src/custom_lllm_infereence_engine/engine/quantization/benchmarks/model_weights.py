"""Discovering which weights a transformer has, without hardcoding them.

Shapes, layer counts and which projections exist are read from the model that
was actually loaded. Nothing here knows Qwen2.5-0.5B's dimensions; it
classifies parameters by the naming convention HuggingFace causal LMs share,
and anything unrecognised is reported as OTHER rather than dropped.

Tied weights
------------
When a model ties its embedding and LM head they are one tensor under two
names. ``named_parameters()`` hides the duplicate by default, which would
silently drop ``lm_head`` from a report; this module asks for duplicates and
then marks them, so the tensor is listed under both names but counted once.
"""

import re
from dataclasses import dataclass
from enum import Enum

import torch

# model.layers.0.self_attn.q_proj.weight -> layer 0
LAYER_INDEX_PATTERN = re.compile(r"\.layers\.(\d+)\.")


class ComponentType(str, Enum):
    """What role a parameter plays."""

    ATTENTION_QUERY = "attention_query"
    ATTENTION_KEY = "attention_key"
    ATTENTION_VALUE = "attention_value"
    ATTENTION_OUTPUT = "attention_output"

    MLP_GATE = "mlp_gate"
    MLP_UP = "mlp_up"
    MLP_DOWN = "mlp_down"

    TOKEN_EMBEDDING = "token_embedding"
    LANGUAGE_MODEL_HEAD = "language_model_head"

    INPUT_LAYERNORM = "input_layernorm"
    POST_ATTENTION_LAYERNORM = "post_attention_layernorm"
    FINAL_NORM = "final_norm"

    BIAS = "bias"
    OTHER = "other"

    @property
    def is_projection(self) -> bool:
        return self in PROJECTION_COMPONENTS

    @property
    def is_normalization(self) -> bool:
        return self in NORMALIZATION_COMPONENTS


PROJECTION_COMPONENTS = frozenset(
    {
        ComponentType.ATTENTION_QUERY,
        ComponentType.ATTENTION_KEY,
        ComponentType.ATTENTION_VALUE,
        ComponentType.ATTENTION_OUTPUT,
        ComponentType.MLP_GATE,
        ComponentType.MLP_UP,
        ComponentType.MLP_DOWN,
    }
)

NORMALIZATION_COMPONENTS = frozenset(
    {
        ComponentType.INPUT_LAYERNORM,
        ComponentType.POST_ATTENTION_LAYERNORM,
        ComponentType.FINAL_NORM,
    }
)

# Components a quantization run leaves alone by default: normalization is
# tiny and sensitive, biases are tiny, and the embedding and head are often
# tied and dominate the parameter count without being matmul weights.
DEFAULT_UNQUANTIZED_COMPONENTS = frozenset(
    NORMALIZATION_COMPONENTS
    | {
        ComponentType.BIAS,
        ComponentType.TOKEN_EMBEDDING,
        ComponentType.LANGUAGE_MODEL_HEAD,
        ComponentType.OTHER,
    }
)

# Checked in order; the first match wins, so bias is tested last.
NAME_PATTERNS: tuple[tuple[str, ComponentType], ...] = (
    ("q_proj", ComponentType.ATTENTION_QUERY),
    ("k_proj", ComponentType.ATTENTION_KEY),
    ("v_proj", ComponentType.ATTENTION_VALUE),
    ("o_proj", ComponentType.ATTENTION_OUTPUT),
    ("out_proj", ComponentType.ATTENTION_OUTPUT),
    ("gate_proj", ComponentType.MLP_GATE),
    ("up_proj", ComponentType.MLP_UP),
    ("down_proj", ComponentType.MLP_DOWN),
    ("embed_tokens", ComponentType.TOKEN_EMBEDDING),
    ("lm_head", ComponentType.LANGUAGE_MODEL_HEAD),
    ("input_layernorm", ComponentType.INPUT_LAYERNORM),
    ("post_attention_layernorm", ComponentType.POST_ATTENTION_LAYERNORM),
)


def classify(name: str) -> ComponentType:
    """Map a parameter name onto its role."""

    for fragment, component in NAME_PATTERNS:
        if fragment in name:
            # A projection's bias is still that projection's parameter, but
            # it is a vector, so it is classified as a bias.
            if name.endswith(".bias"):
                return ComponentType.BIAS
            return component

    if name.endswith(".bias"):
        return ComponentType.BIAS

    # The trunk's final norm, distinguished from a layer's own norms by
    # having no layer index.
    if name.endswith("norm.weight") and LAYER_INDEX_PATTERN.search(name) is None:
        return ComponentType.FINAL_NORM

    return ComponentType.OTHER


def layer_index_of(name: str) -> int | None:
    """The transformer layer a parameter belongs to, or None if it is global."""

    match = LAYER_INDEX_PATTERN.search(name)

    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class WeightDescriptor:
    """One parameter, described without being copied."""

    name: str
    component: ComponentType
    layer_index: int | None

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    number_of_parameters: int

    # True when another name earlier in the listing points at this storage.
    is_tied: bool
    tied_to: str | None

    @property
    def is_quantizable_by_default(self) -> bool:
        """Whether a default run would quantize this tensor."""

        if self.is_tied:
            return False

        if self.component in DEFAULT_UNQUANTIZED_COMPONENTS:
            return False

        # A quantizer needs a channel axis to scale along.
        return len(self.shape) >= 2

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "component": self.component.value,
            "layer_index": self.layer_index,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "device": str(self.device),
            "number_of_parameters": self.number_of_parameters,
            "is_tied": self.is_tied,
            "tied_to": self.tied_to,
            "quantizable": self.is_quantizable_by_default,
        }


def describe_model(model: torch.nn.Module) -> list[WeightDescriptor]:
    """Every parameter, classified, with tied storage marked.

    Duplicates are requested deliberately: a tied LM head would otherwise be
    missing from the listing entirely.
    """

    seen_storage: dict[int, str] = {}

    descriptors = []

    for name, parameter in model.named_parameters(remove_duplicate=False):

        pointer = parameter.data_ptr()

        owner = seen_storage.get(pointer)

        if owner is None:
            seen_storage[pointer] = name

        descriptors.append(
            WeightDescriptor(
                name=name,
                component=classify(name),
                layer_index=layer_index_of(name),
                shape=tuple(parameter.shape),
                dtype=parameter.dtype,
                device=parameter.device,
                number_of_parameters=parameter.numel(),
                is_tied=owner is not None,
                tied_to=owner,
            )
        )

    return descriptors


def layer_indices(descriptors: list[WeightDescriptor]) -> list[int]:
    """Every transformer layer index present, ascending."""

    return sorted(
        {
            descriptor.layer_index
            for descriptor in descriptors
            if descriptor.layer_index is not None
        }
    )


def select_layers(
    descriptors: list[WeightDescriptor],
    selection: str | list[int],
) -> list[int]:
    """Resolve a layer selection against the model that was loaded.

    ``selection`` is "first", "middle", "last", "ends", "all", or an explicit
    list of indices.
    """

    available = layer_indices(descriptors)

    if not available:
        return []

    if isinstance(selection, (list, tuple)):
        unknown = [index for index in selection if index not in available]

        if unknown:
            raise ValueError(
                f"No such transformer layers: {unknown}; "
                f"this model has {available[0]}..{available[-1]}"
            )

        return sorted(set(selection))

    if selection == "all":
        return available

    if selection == "first":
        return [available[0]]

    if selection == "last":
        return [available[-1]]

    if selection == "middle":
        return [available[len(available) // 2]]

    if selection == "ends":
        return sorted({available[0], available[len(available) // 2], available[-1]})

    raise ValueError(
        f"Unknown layer selection {selection!r}; expected first, middle, "
        "last, ends, all, or a list of indices"
    )


def filter_descriptors(
    descriptors: list[WeightDescriptor],
    layers: list[int] | None = None,
    components: frozenset[ComponentType] | None = None,
    quantizable_only: bool = True,
) -> list[WeightDescriptor]:
    """Narrow a listing to what a benchmark case should cover."""

    selected = []

    for descriptor in descriptors:

        if quantizable_only and not descriptor.is_quantizable_by_default:
            continue

        if components is not None and descriptor.component not in components:
            continue

        if layers is not None and descriptor.layer_index is not None:
            if descriptor.layer_index not in layers:
                continue

        selected.append(descriptor)

    return selected


def parameter_totals(descriptors: list[WeightDescriptor]) -> dict:
    """Parameter and byte counts, counting tied storage once."""

    total = 0
    unique = 0
    bytes_total = 0

    for descriptor in descriptors:

        total += descriptor.number_of_parameters

        if descriptor.is_tied:
            continue

        unique += descriptor.number_of_parameters

        element_size = torch.empty((), dtype=descriptor.dtype).element_size()

        bytes_total += descriptor.number_of_parameters * element_size

    return {
        "parameters_including_tied": total,
        "unique_parameters": unique,
        "unique_bytes": bytes_total,
        "tied_tensors": sum(1 for item in descriptors if item.is_tied),
    }
