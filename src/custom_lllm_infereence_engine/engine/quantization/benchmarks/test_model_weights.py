"""Coverage for dynamic model weight discovery.

Built on a synthetic module that mirrors the HuggingFace causal-LM naming,
so discovery, classification, tied-weight detection and layer selection are
all tested without downloading anything.
"""

import pytest
import torch
from torch import nn

from custom_lllm_infereence_engine.engine.quantization.benchmarks.model_weights import (
    DEFAULT_UNQUANTIZED_COMPONENTS,
    ComponentType,
    classify,
    describe_model,
    filter_descriptors,
    layer_index_of,
    layer_indices,
    parameter_totals,
    select_layers,
)

HIDDEN = 16
KV = 8
INTERMEDIATE = 32
VOCAB = 40


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=True)
        self.k_proj = nn.Linear(HIDDEN, KV, bias=True)
        self.v_proj = nn.Linear(HIDDEN, KV, bias=True)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()
        self.input_layernorm = nn.LayerNorm(HIDDEN, bias=False)
        self.post_attention_layernorm = nn.LayerNorm(HIDDEN, bias=False)


class Trunk(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(Layer() for _ in range(layers))
        self.norm = nn.LayerNorm(HIDDEN, bias=False)


class CausalLM(nn.Module):
    """Mirrors the parameter names a Qwen2-style model exposes."""

    def __init__(self, layers=4, tie_weights=False):
        super().__init__()
        self.model = Trunk(layers)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

        if tie_weights:
            self.lm_head.weight = self.model.embed_tokens.weight


@pytest.fixture
def model():
    torch.manual_seed(0)
    return CausalLM(layers=4)


@pytest.fixture
def tied_model():
    torch.manual_seed(0)
    return CausalLM(layers=2, tie_weights=True)


class TestClassification:

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("model.layers.0.self_attn.q_proj.weight", ComponentType.ATTENTION_QUERY),
            ("model.layers.0.self_attn.k_proj.weight", ComponentType.ATTENTION_KEY),
            ("model.layers.0.self_attn.v_proj.weight", ComponentType.ATTENTION_VALUE),
            ("model.layers.0.self_attn.o_proj.weight", ComponentType.ATTENTION_OUTPUT),
            ("encoder.layers.3.attn.out_proj.weight", ComponentType.ATTENTION_OUTPUT),
            ("model.layers.0.mlp.gate_proj.weight", ComponentType.MLP_GATE),
            ("model.layers.0.mlp.up_proj.weight", ComponentType.MLP_UP),
            ("model.layers.0.mlp.down_proj.weight", ComponentType.MLP_DOWN),
            ("model.embed_tokens.weight", ComponentType.TOKEN_EMBEDDING),
            ("lm_head.weight", ComponentType.LANGUAGE_MODEL_HEAD),
            ("model.layers.0.input_layernorm.weight", ComponentType.INPUT_LAYERNORM),
            (
                "model.layers.0.post_attention_layernorm.weight",
                ComponentType.POST_ATTENTION_LAYERNORM,
            ),
            ("model.norm.weight", ComponentType.FINAL_NORM),
        ],
    )
    def test_known_names(self, name, expected):
        assert classify(name) is expected

    @pytest.mark.parametrize(
        "name",
        [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.mlp.down_proj.bias",
            "lm_head.bias",
            "something.bias",
        ],
    )
    def test_a_bias_is_a_bias_whatever_it_belongs_to(self, name):
        assert classify(name) is ComponentType.BIAS

    @pytest.mark.parametrize(
        "name",
        ["model.rotary_emb.inv_freq", "adapter.alpha", "unknown.weight"],
    )
    def test_an_unrecognised_name_is_reported_not_dropped(self, name):
        assert classify(name) is ComponentType.OTHER

    def test_a_layer_norm_inside_a_layer_is_not_the_final_norm(self):
        assert (
            classify("model.layers.5.input_layernorm.weight")
            is ComponentType.INPUT_LAYERNORM
        )

    def test_projections_and_norms_are_grouped(self):
        assert ComponentType.ATTENTION_QUERY.is_projection is True
        assert ComponentType.MLP_DOWN.is_projection is True
        assert ComponentType.FINAL_NORM.is_normalization is True
        assert ComponentType.BIAS.is_projection is False

    def test_the_default_exclusions(self):
        for component in (
            ComponentType.INPUT_LAYERNORM,
            ComponentType.BIAS,
            ComponentType.TOKEN_EMBEDDING,
            ComponentType.LANGUAGE_MODEL_HEAD,
        ):
            assert component in DEFAULT_UNQUANTIZED_COMPONENTS

        assert ComponentType.MLP_GATE not in DEFAULT_UNQUANTIZED_COMPONENTS


class TestLayerIndex:

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("model.layers.0.self_attn.q_proj.weight", 0),
            ("model.layers.23.mlp.up_proj.weight", 23),
            ("model.embed_tokens.weight", None),
            ("model.norm.weight", None),
            ("lm_head.weight", None),
        ],
    )
    def test_extraction(self, name, expected):
        assert layer_index_of(name) == expected


class TestDiscovery:

    def test_every_parameter_is_described(self, model):
        descriptors = describe_model(model)
        expected = len(list(model.named_parameters(remove_duplicate=False)))
        assert len(descriptors) == expected

    def test_shapes_and_dtypes_come_from_the_model(self, model):
        descriptors = {item.name: item for item in describe_model(model)}
        query = descriptors["model.layers.0.self_attn.q_proj.weight"]

        assert query.shape == (HIDDEN, HIDDEN)
        assert query.dtype is torch.float32
        assert query.number_of_parameters == HIDDEN * HIDDEN

        key = descriptors["model.layers.0.self_attn.k_proj.weight"]
        assert key.shape == (KV, HIDDEN)

    def test_grouped_query_attention_shapes_are_not_assumed(self, model):
        """K and V are narrower than Q here, and discovery just reports it."""
        descriptors = {item.name: item for item in describe_model(model)}
        assert (
            descriptors["model.layers.0.self_attn.k_proj.weight"].shape[0]
            < descriptors["model.layers.0.self_attn.q_proj.weight"].shape[0]
        )

    def test_the_layer_count_is_discovered(self, model):
        assert layer_indices(describe_model(model)) == [0, 1, 2, 3]

    def test_all_the_expected_components_are_found(self, model):
        found = {item.component for item in describe_model(model)}
        for component in (
            ComponentType.ATTENTION_QUERY,
            ComponentType.ATTENTION_KEY,
            ComponentType.ATTENTION_VALUE,
            ComponentType.ATTENTION_OUTPUT,
            ComponentType.MLP_GATE,
            ComponentType.MLP_UP,
            ComponentType.MLP_DOWN,
            ComponentType.TOKEN_EMBEDDING,
            ComponentType.LANGUAGE_MODEL_HEAD,
            ComponentType.INPUT_LAYERNORM,
            ComponentType.POST_ATTENTION_LAYERNORM,
            ComponentType.FINAL_NORM,
            ComponentType.BIAS,
        ):
            assert component in found

    def test_biases_are_found_where_present(self, model):
        biases = [
            item.name
            for item in describe_model(model)
            if item.component is ComponentType.BIAS
        ]
        assert "model.layers.0.self_attn.q_proj.bias" in biases
        # o_proj was built without one.
        assert "model.layers.0.self_attn.o_proj.bias" not in biases

    def test_as_dict_is_serializable(self, model):
        row = describe_model(model)[0].as_dict()
        assert isinstance(row["shape"], list)
        assert isinstance(row["dtype"], str)


class TestTiedWeights:

    def test_an_untied_model_has_no_tied_tensors(self, model):
        assert all(not item.is_tied for item in describe_model(model))

    def test_a_tied_head_is_detected(self, tied_model):
        descriptors = {item.name: item for item in describe_model(tied_model)}

        head = descriptors["lm_head.weight"]

        assert head.is_tied is True
        assert head.tied_to == "model.embed_tokens.weight"

    def test_the_tied_tensor_is_still_listed(self, tied_model):
        """named_parameters hides it by default, which would drop the head
        from a report entirely."""
        names = [item.name for item in describe_model(tied_model)]
        assert "lm_head.weight" in names
        assert "model.embed_tokens.weight" in names

    def test_a_tied_tensor_is_not_quantized_by_default(self, tied_model):
        descriptors = {item.name: item for item in describe_model(tied_model)}
        assert descriptors["lm_head.weight"].is_quantizable_by_default is False

    def test_tied_storage_is_counted_once(self, tied_model):
        totals = parameter_totals(describe_model(tied_model))

        assert totals["tied_tensors"] == 1
        assert (
            totals["parameters_including_tied"] - totals["unique_parameters"]
            == VOCAB * HIDDEN
        )

    def test_an_untied_model_counts_everything_once(self, model):
        totals = parameter_totals(describe_model(model))
        assert (
            totals["parameters_including_tied"] == totals["unique_parameters"]
        )
        assert totals["tied_tensors"] == 0

    def test_unique_bytes_follows_the_dtype(self, model):
        totals = parameter_totals(describe_model(model))
        assert totals["unique_bytes"] == totals["unique_parameters"] * 4


class TestQuantizability:

    def test_projections_are_quantized_by_default(self, model):
        descriptors = {item.name: item for item in describe_model(model)}
        for name in (
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ):
            assert descriptors[name].is_quantizable_by_default is True

    def test_norms_biases_embeddings_and_the_head_are_left_alone(self, model):
        descriptors = {item.name: item for item in describe_model(model)}
        for name in (
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.bias",
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
        ):
            assert descriptors[name].is_quantizable_by_default is False

    def test_a_one_dimensional_tensor_has_no_channel_axis(self, model):
        descriptors = {item.name: item for item in describe_model(model)}
        norm = descriptors["model.norm.weight"]
        assert len(norm.shape) == 1
        assert norm.is_quantizable_by_default is False


class TestLayerSelection:

    def test_first_middle_last(self, model):
        descriptors = describe_model(model)
        assert select_layers(descriptors, "first") == [0]
        assert select_layers(descriptors, "middle") == [2]
        assert select_layers(descriptors, "last") == [3]

    def test_ends_takes_three(self, model):
        assert select_layers(describe_model(model), "ends") == [0, 2, 3]

    def test_all_takes_everything(self, model):
        assert select_layers(describe_model(model), "all") == [0, 1, 2, 3]

    def test_explicit_indices(self, model):
        assert select_layers(describe_model(model), [3, 1]) == [1, 3]

    def test_duplicate_indices_collapse(self, model):
        assert select_layers(describe_model(model), [1, 1, 2]) == [1, 2]

    def test_an_unknown_index_is_refused(self, model):
        with pytest.raises(ValueError, match="No such transformer layers"):
            select_layers(describe_model(model), [99])

    def test_the_rejection_names_the_available_range(self, model):
        with pytest.raises(ValueError) as exc:
            select_layers(describe_model(model), [99])
        assert "0..3" in str(exc.value)

    def test_an_unknown_selection_name_is_refused(self, model):
        with pytest.raises(ValueError, match="Unknown layer selection"):
            select_layers(describe_model(model), "penultimate")

    def test_a_model_without_layers_selects_nothing(self):
        assert select_layers([], "all") == []
        assert select_layers([], "first") == []

    def test_a_single_layer_model(self):
        descriptors = describe_model(CausalLM(layers=1))
        assert select_layers(descriptors, "first") == [0]
        assert select_layers(descriptors, "middle") == [0]
        assert select_layers(descriptors, "last") == [0]
        assert select_layers(descriptors, "ends") == [0]


class TestFiltering:

    def test_only_quantizable_tensors_by_default(self, model):
        selected = filter_descriptors(describe_model(model))
        assert all(item.is_quantizable_by_default for item in selected)

    def test_a_layer_filter_keeps_global_tensors(self, model):
        """Embeddings and the final norm have no layer index, so a layer
        filter must not silently drop them when they are requested."""
        selected = filter_descriptors(
            describe_model(model), layers=[0], quantizable_only=False
        )
        names = {item.name for item in selected}
        assert "model.norm.weight" in names
        assert "model.layers.1.self_attn.q_proj.weight" not in names

    def test_a_layer_filter_narrows_the_layers(self, model):
        selected = filter_descriptors(describe_model(model), layers=[0])
        layers = {
            item.layer_index
            for item in selected
            if item.layer_index is not None
        }
        assert layers == {0}

    def test_a_component_filter(self, model):
        selected = filter_descriptors(
            describe_model(model),
            components=frozenset({ComponentType.MLP_DOWN}),
        )
        assert selected
        assert all(
            item.component is ComponentType.MLP_DOWN for item in selected
        )

    def test_the_seven_projections_per_layer(self, model):
        selected = filter_descriptors(describe_model(model), layers=[0])
        assert len(selected) == 7

    def test_filtering_everything_out(self, model):
        assert (
            filter_descriptors(
                describe_model(model),
                components=frozenset({ComponentType.OTHER}),
            )
            == []
        )
