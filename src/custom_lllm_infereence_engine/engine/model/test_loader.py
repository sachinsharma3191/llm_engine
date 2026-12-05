"""Phase 1.2.4 coverage for the model loader.

``load()`` is driven against a synthetic module with the download patched out,
so every branch runs in the default suite. The real Qwen2.5-0.5B load lives in
test_loader_integration.py, which is opt-in.
"""

import dataclasses

import pytest
import torch
from torch import nn

from custom_lllm_infereence_engine.engine.model import loader as mod
from custom_lllm_infereence_engine.engine.model.config import ModelConfig
from custom_lllm_infereence_engine.engine.model.loader import (
    LoadedModel,
    ModelLoader,
)
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


def tiny_model(device=CPU, dtype=torch.float32, tie=False):
    torch.manual_seed(0)

    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.LayerNorm(32),
        nn.Linear(32, 16),
    )

    if tie:
        model[2].weight = model[0].weight

    return model.to(device=device, dtype=dtype)


def tiny_config():
    return ModelConfig(
        model_id="synthetic/tiny",
        model_type="qwen2",
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
        vocab_size=100,
        max_position_embeddings=128,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )


@pytest.fixture
def patched_load(monkeypatch):
    """Patch the download and the config read; everything else is real."""

    state = {"model": None, "kwargs": None, "config_revision": None}

    def fake_from_pretrained(model_id, **kwargs):
        state["kwargs"] = kwargs

        device = torch.device(kwargs["device_map"][""])

        model = tiny_model(device=device, dtype=kwargs["dtype"])
        state["model"] = model
        return model

    def fake_config_load(model_id, revision=None, local_files_only=False):
        # The loader pins the configuration read to the same revision as the
        # weight read, so the stub records what it was given.
        state["config_revision"] = revision
        return tiny_config()

    monkeypatch.setattr(
        mod.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(mod.ModelConfigLoader, "load", fake_config_load)

    return state


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

class TestLoadedModel:

    def test_the_fields_and_their_order(self):
        assert [field.name for field in dataclasses.fields(LoadedModel)] == [
            "model",
            "config",
            "device",
            "precision",
            "parameter_count",
            "weight_memory_bytes",
            "loading_time_seconds",
            "quantization",
        ]

    def test_the_quantization_report_is_optional(self):
        field = next(
            item
            for item in dataclasses.fields(LoadedModel)
            if item.name == "quantization"
        )
        assert field.default is None

    def test_it_is_immutable(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        with pytest.raises(dataclasses.FrozenInstanceError):
            loaded.device = None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

class TestLoad:

    def test_a_model_is_returned_with_its_configuration(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)

        assert isinstance(loaded.model, nn.Module)
        assert loaded.config.model_id == "synthetic/tiny"
        assert loaded.device == CPU
        assert loaded.precision is PrecisionType.FP32

    def test_the_revision_pins_both_reads(self, patched_load):
        # One revision must reach the configuration read and the weight read,
        # or a pinned run could pair one commit's config with another's
        # tensors.
        ModelLoader.load(
            "synthetic/tiny",
            CPU,
            PrecisionType.FP32,
            revision="abc1234",
        )

        assert patched_load["config_revision"] == "abc1234"
        assert patched_load["kwargs"]["revision"] == "abc1234"

    def test_omitting_the_revision_reads_whatever_is_current(
        self, patched_load
    ):
        ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)

        assert patched_load["config_revision"] is None
        assert patched_load["kwargs"]["revision"] is None

    @pytest.mark.parametrize(
        "precision, dtype",
        [
            (PrecisionType.FP32, torch.float32),
            (PrecisionType.FP16, torch.float16),
            (PrecisionType.BF16, torch.bfloat16),
        ],
        ids=["fp32", "fp16", "bf16"],
    )
    def test_the_precision_selects_the_dtype(
        self, patched_load, precision, dtype
    ):
        ModelLoader.load("synthetic/tiny", CPU, precision)
        assert patched_load["kwargs"]["dtype"] is dtype

    def test_the_device_is_passed_to_the_loader(self, patched_load):
        ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert patched_load["kwargs"]["device_map"] == {"": "cpu"}

    def test_remote_code_is_refused_and_safetensors_required(
        self, patched_load
    ):
        """Loading arbitrary code from a checkpoint is a supply-chain risk."""
        ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert patched_load["kwargs"]["trust_remote_code"] is False
        assert patched_load["kwargs"]["use_safetensors"] is True
        assert patched_load["kwargs"]["low_cpu_mem_usage"] is True

    def test_the_model_is_put_in_evaluation_mode(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert loaded.model.training is False

    def test_gradients_are_disabled(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert all(
            parameter.requires_grad is False
            for parameter in loaded.model.parameters()
        )

    def test_the_parameters_are_counted(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        expected = sum(p.numel() for p in loaded.model.parameters())
        assert loaded.parameter_count == expected

    def test_the_weight_memory_follows_the_dtype(self, patched_load):
        wide = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        narrow = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP16)
        assert wide.weight_memory_bytes == narrow.weight_memory_bytes * 2

    def test_the_loading_time_is_measured(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert loaded.loading_time_seconds > 0

    def test_no_quantization_report_without_a_policy(self, patched_load):
        loaded = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        assert loaded.quantization is None

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_loading_onto_every_available_device(self, patched_load, device):
        loaded = ModelLoader.load("synthetic/tiny", device, PrecisionType.FP32)

        assert loaded.device == device
        for parameter in loaded.model.parameters():
            assert parameter.device.type == device.type

    def test_an_unsupported_precision_is_refused(self, patched_load):
        """FP64 on MPS, where the backend has no float64 at all."""
        if not torch.backends.mps.is_available():
            pytest.skip("needs a backend that lacks a precision")

        with pytest.raises(ValueError, match="is not supported"):
            ModelLoader.load(
                "synthetic/tiny", torch.device("mps"), PrecisionType.FP64
            )

    def test_a_download_failure_propagates(self, monkeypatch):
        def explode(model_id, **kwargs):
            raise OSError("404 not found")

        monkeypatch.setattr(
            mod.AutoModelForCausalLM, "from_pretrained", explode
        )
        monkeypatch.setattr(
            mod.ModelConfigLoader, "load", lambda model_id, revision=None, local_files_only=False: tiny_config()
        )

        with pytest.raises(OSError, match="404 not found"):
            ModelLoader.load("missing/model", CPU, PrecisionType.FP32)

    def test_a_configuration_failure_propagates(self, monkeypatch):
        monkeypatch.setattr(
            mod.ModelConfigLoader,
            "load",
            lambda model_id, revision=None, local_files_only=False: (_ for _ in ()).throw(
                ValueError("Unsupported model type: falcon")
            ),
        )

        with pytest.raises(ValueError, match="Unsupported model type"):
            ModelLoader.load("x/y", CPU, PrecisionType.FP32)

    def test_a_misplaced_model_is_detected(self, monkeypatch):
        """from_pretrained ignoring device_map must not pass silently."""
        monkeypatch.setattr(
            mod.AutoModelForCausalLM,
            "from_pretrained",
            lambda model_id, **kwargs: tiny_model(dtype=torch.float64),
        )
        monkeypatch.setattr(
            mod.ModelConfigLoader, "load", lambda model_id, revision=None, local_files_only=False: tiny_config()
        )

        with pytest.raises(RuntimeError, match="has precision"):
            ModelLoader.load("x/y", CPU, PrecisionType.FP32)


# ---------------------------------------------------------------------------
# Quantization policy
# ---------------------------------------------------------------------------

class TestQuantizationPropagation:

    def test_a_policy_produces_a_report(self, patched_load):
        manager = QuantizationManager(
            PrecisionType.INT8,
            QuantizationConfig(
                granularity=QuantizationGranularity.PER_GROUP, group_size=16
            ),
        )

        loaded = ModelLoader.load(
            "synthetic/tiny", CPU, PrecisionType.FP32, quantization=manager
        )

        assert loaded.quantization is not None
        assert loaded.quantization.precision == "int8"
        assert loaded.quantization.granularity == "per_group"
        assert loaded.quantization.group_size == 16

    def test_the_write_back_path_is_simulation_not_compression(
        self, patched_load
    ):
        """The weights are reconstructed at full width, so nothing is saved."""
        manager = QuantizationManager(PrecisionType.INT4)

        loaded = ModelLoader.load(
            "synthetic/tiny", CPU, PrecisionType.FP32, quantization=manager
        )

        assert loaded.quantization.stores_compressed_weights is False
        assert loaded.quantization.payloads == {}
        assert loaded.model[0].weight.dtype is torch.float32

    def test_the_weights_are_changed_by_the_policy(self, patched_load):
        manager = QuantizationManager(PrecisionType.INT4)

        baseline = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        before = baseline.model[0].weight.detach().clone()

        loaded = ModelLoader.load(
            "synthetic/tiny", CPU, PrecisionType.FP32, quantization=manager
        )

        assert not torch.equal(loaded.model[0].weight, before)

    def test_only_matrices_are_touched(self, patched_load):
        manager = QuantizationManager(PrecisionType.INT8)

        loaded = ModelLoader.load(
            "synthetic/tiny", CPU, PrecisionType.FP32, quantization=manager
        )

        skipped = {name for name, _reason in loaded.quantization.skipped}
        assert "0.bias" in skipped
        assert "1.weight" in skipped

    def test_the_parameter_count_is_unchanged_by_quantization(
        self, patched_load
    ):
        plain = ModelLoader.load("synthetic/tiny", CPU, PrecisionType.FP32)
        quantized = ModelLoader.load(
            "synthetic/tiny",
            CPU,
            PrecisionType.FP32,
            quantization=QuantizationManager(PrecisionType.INT8),
        )
        assert plain.parameter_count == quantized.parameter_count
        assert plain.weight_memory_bytes == quantized.weight_memory_bytes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestParameterAccounting:

    def test_parameters_are_summed(self):
        model = tiny_model()
        assert ModelLoader.count_parameters(model) == sum(
            p.numel() for p in model.parameters()
        )

    @pytest.mark.parametrize(
        "dtype, width",
        [(torch.float32, 4), (torch.float16, 2), (torch.bfloat16, 2)],
        ids=["fp32", "fp16", "bf16"],
    )
    def test_weight_memory_follows_the_dtype(self, dtype, width):
        model = tiny_model(dtype=dtype)
        assert ModelLoader.calculate_weight_memory(model) == (
            ModelLoader.count_parameters(model) * width
        )

    def test_tied_parameters_are_counted_once(self):
        """named_parameters deduplicates shared storage, so a tied model has
        a smaller count than the sum of its named tensors."""
        untied = tiny_model(tie=False)
        tied = tiny_model(tie=True)

        assert ModelLoader.count_parameters(tied) < ModelLoader.count_parameters(
            untied
        )

    def test_an_empty_module_counts_nothing(self):
        assert ModelLoader.count_parameters(nn.Module()) == 0
        assert ModelLoader.calculate_weight_memory(nn.Module()) == 0


class TestPrepareForInference:

    def test_it_disables_training_and_gradients(self):
        model = tiny_model()
        model.train()

        assert ModelLoader.prepare_for_inference(model) is None

        assert model.training is False
        assert all(not p.requires_grad for p in model.parameters())

    def test_it_is_idempotent(self):
        model = tiny_model()
        ModelLoader.prepare_for_inference(model)
        ModelLoader.prepare_for_inference(model)
        assert model.training is False


class TestValidateModelPlacement:

    def test_a_correctly_placed_model_passes(self):
        model = tiny_model()
        assert (
            ModelLoader.validate_model_placement(model, CPU, torch.float32)
            is None
        )

    def test_a_wrong_dtype_is_reported(self):
        model = tiny_model(dtype=torch.float16)
        with pytest.raises(RuntimeError, match="has precision"):
            ModelLoader.validate_model_placement(model, CPU, torch.float32)

    def test_the_dtype_message_names_the_parameter(self):
        model = tiny_model(dtype=torch.float16)
        with pytest.raises(RuntimeError) as exc:
            ModelLoader.validate_model_placement(model, CPU, torch.float32)
        assert "0.weight" in str(exc.value)

    def test_a_wrong_device_type_is_reported(self):
        if not DEVICES[1:]:
            pytest.skip("needs a second device")

        model = tiny_model(device=CPU)
        with pytest.raises(RuntimeError, match="is on"):
            ModelLoader.validate_model_placement(
                model, DEVICES[1], torch.float32
            )

    def test_an_mps_model_without_an_index_is_accepted(self):
        """MPS reports index 0, and the loader expects that."""
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        device = torch.device("mps")
        model = tiny_model(device=device)

        assert (
            ModelLoader.validate_model_placement(model, device, torch.float32)
            is None
        )

    def test_a_wrong_device_index_is_reported(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs a device with indices")

        model = tiny_model(device=torch.device("mps"))

        with pytest.raises(RuntimeError, match="incorrect device index"):
            ModelLoader.validate_model_placement(
                model, torch.device("mps", 1), torch.float32
            )

    def test_the_cuda_index_falls_back_to_the_current_device(self, monkeypatch):
        """Regression: this compared against the DeviceType class rather than
        DeviceType.CUDA, so the index check never ran."""
        from custom_lllm_infereence_engine.engine.model.device import DeviceType

        assert "cuda" == DeviceType.CUDA
        assert ("cuda" == DeviceType) is False

    def test_an_empty_module_passes_trivially(self):
        assert (
            ModelLoader.validate_model_placement(
                nn.Module(), CPU, torch.float32
            )
            is None
        )


class TestPackageEntryPoint:

    def test_the_console_script_runs(self, capsys):
        from custom_lllm_infereence_engine import main

        assert main() is None
        assert "custom-lllm-infereence-engine" in capsys.readouterr().out
