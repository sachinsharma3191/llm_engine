"""Phase 1.2.4 against the real Qwen2.5-0.5B.

Downloads and loads a ~1 GB checkpoint, so it is skipped unless asked for:

    RUN_MODEL_TESTS=1 uv run pytest -q -k loader_integration

Everything these tests assert about load() is also covered against a
synthetic module in test_loader.py, which runs by default. This file exists to
confirm the real checkpoint behaves as that stand-in does.
"""

import os

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks.model_weights import (
    ComponentType,
    describe_model,
    layer_indices,
    parameter_totals,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="set RUN_MODEL_TESTS=1 to download and load the real model",
)


@pytest.fixture(scope="module")
def loaded():
    """Loaded once; every test here reads it without modifying it."""

    device = DeviceManager.detect_device()

    return ModelLoader.load(MODEL_ID, device, PrecisionType.FP16)


class TestRealModelLoad:

    def test_it_loads_at_the_requested_precision(self, loaded):
        assert loaded.precision is PrecisionType.FP16

        for parameter in loaded.model.parameters():
            assert parameter.dtype is torch.float16

    def test_every_parameter_is_on_the_requested_device(self, loaded):
        for parameter in loaded.model.parameters():
            assert parameter.device.type == loaded.device.type

    def test_it_is_ready_for_inference(self, loaded):
        assert loaded.model.training is False
        assert all(
            not parameter.requires_grad
            for parameter in loaded.model.parameters()
        )

    def test_the_parameter_count_matches_the_published_size(self, loaded):
        # Qwen2.5-0.5B: 494M unique parameters, with a tied LM head.
        assert 490_000_000 < loaded.parameter_count < 500_000_000

    def test_the_weight_memory_matches_the_count_at_two_bytes(self, loaded):
        assert loaded.weight_memory_bytes == loaded.parameter_count * 2

    def test_the_loading_time_is_recorded(self, loaded):
        assert loaded.loading_time_seconds > 0

    def test_the_configuration_was_read_from_the_checkpoint(self, loaded):
        config = loaded.config

        assert config.model_type == "qwen2"
        assert config.num_hidden_layers == 24
        assert config.hidden_size == 896
        assert config.tie_word_embeddings is True
        assert config.is_gqa is True

    def test_the_configuration_agrees_with_the_loaded_weights(self, loaded):
        """The discovered layer count must match what the config claims."""
        descriptors = describe_model(loaded.model)
        assert len(layer_indices(descriptors)) == loaded.config.num_hidden_layers

    def test_the_projection_shapes_follow_the_configuration(self, loaded):
        descriptors = {item.name: item for item in describe_model(loaded.model)}

        query = descriptors["model.layers.0.self_attn.q_proj.weight"]
        key = descriptors["model.layers.0.self_attn.k_proj.weight"]

        assert query.shape == (loaded.config.hidden_size, loaded.config.hidden_size)
        # Grouped-query attention: K is narrower than Q.
        assert key.shape[0] < query.shape[0]

    def test_the_tied_head_is_detected_and_counted_once(self, loaded):
        descriptors = describe_model(loaded.model)
        totals = parameter_totals(descriptors)

        tied = [item for item in descriptors if item.is_tied]

        assert len(tied) == 1
        assert tied[0].name == "lm_head.weight"
        assert tied[0].tied_to == "model.embed_tokens.weight"

        assert totals["unique_parameters"] == loaded.parameter_count
        assert (
            totals["parameters_including_tied"] > totals["unique_parameters"]
        )

    def test_every_expected_component_is_present(self, loaded):
        found = {item.component for item in describe_model(loaded.model)}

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

    def test_an_unsupported_precision_is_refused_not_downgraded(self, loaded):
        """FP64 on MPS must fail rather than quietly loading in float32."""
        if loaded.device.type != "mps":
            pytest.skip("needs a backend that lacks a precision")

        with pytest.raises(ValueError, match="is not supported"):
            ModelLoader.load(MODEL_ID, loaded.device, PrecisionType.FP64)

    def test_a_missing_model_fails_clearly(self, loaded):
        with pytest.raises(Exception):
            ModelLoader.load(
                "definitely/not-a-real-model-id", loaded.device,
                PrecisionType.FP16,
            )
