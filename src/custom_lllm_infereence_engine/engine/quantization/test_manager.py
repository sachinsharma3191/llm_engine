"""Coverage for quantization.manager and the loader's propagation.

``ModelLoader.load`` itself needs a model download, so what is tested here is
the propagation surface it depends on: the manager that does the work, and the
optional field on ``LoadedModel`` that carries the result.
"""

import dataclasses

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.loader import LoadedModel
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    DEFAULT_MINIMUM_DIMENSIONS,
    ModuleReport,
    QuantizationManager,
    WeightReport,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

CPU = torch.device("cpu")


def toy_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.LayerNorm(128),
        torch.nn.Linear(128, 32),
    )


def grouped_config(group_size=32):
    return QuantizationConfig(granularity=PER_GROUP, group_size=group_size)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction:

    def test_without_a_config_the_policy_is_per_tensor(self):
        manager = QuantizationManager(PrecisionType.INT8)
        assert manager.granularity is PER_TENSOR
        assert manager.group_size is None
        assert manager.config is None

    def test_with_a_config_the_policy_is_reported(self):
        manager = QuantizationManager(PrecisionType.INT4, grouped_config(64))
        assert manager.granularity is PER_GROUP
        assert manager.group_size == 64

    def test_per_channel_has_no_group_size(self):
        manager = QuantizationManager(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_CHANNEL),
        )
        assert manager.granularity is PER_CHANNEL
        assert manager.group_size is None

    def test_a_raw_string_precision_is_coerced(self):
        assert QuantizationManager("int8").precision is PrecisionType.INT8

    def test_the_quantizer_is_resolved_once(self):
        manager = QuantizationManager(PrecisionType.INT8, grouped_config())
        assert manager.quantizer is manager.quantizer

    def test_an_impossible_policy_fails_at_construction(self):
        """FP32 has no scale to vary, so the rejection happens here rather
        than on the first weight."""
        with pytest.raises(ValueError, match="direct conversion format"):
            QuantizationManager(PrecisionType.FP32, grouped_config())

    def test_the_implementation_kind_is_exposed(self):
        assert QuantizationManager(PrecisionType.INT8).implementation == "native"
        assert QuantizationManager(PrecisionType.INT4).implementation == "emulated"

    def test_support_is_answered_per_device(self):
        manager = QuantizationManager(PrecisionType.INT8)
        assert manager.is_supported(CPU) is True
        assert manager.unsupported_reason(CPU) is None

    def test_an_unsupported_format_reports_a_reason(self):
        manager = QuantizationManager(PrecisionType.FP64)
        if torch.backends.mps.is_available():
            mps = torch.device("mps")
            assert manager.is_supported(mps) is False
            assert "mps" in manager.unsupported_reason(mps)
        else:
            pytest.skip("needs a backend that lacks float64")


# ---------------------------------------------------------------------------
# Single tensors
# ---------------------------------------------------------------------------

class TestSingleTensors:

    def test_quantize_and_dequantize_delegate(self):
        manager = QuantizationManager(PrecisionType.INT8, grouped_config())
        weights = torch.randn(8, 64)
        quantized = manager.quantize(weights)
        result = manager.dequantize(quantized)
        assert result.shape == weights.shape
        assert quantized.layout.num_groups == 8 * 2

    def test_measure_reports_every_field(self):
        manager = QuantizationManager(PrecisionType.INT4, grouped_config(64))
        report, quantized, reconstructed = manager.measure(
            "layer.weight", torch.randn(8, 128)
        )

        assert isinstance(report, WeightReport)
        assert report.name == "layer.weight"
        assert report.precision == "int4"
        assert report.granularity == "per_group"
        assert report.group_size == 64
        assert report.num_parameters == 1024
        assert report.num_groups == 16
        assert report.padding_elements == 0
        assert report.data_memory_bytes == 512
        assert report.metadata_memory_bytes == 64
        assert report.total_memory_bytes == 576
        assert report.original_memory_bytes == 4096
        assert report.compression_ratio == pytest.approx(4096 / 576)
        assert report.mean_absolute_error > 0
        assert report.max_absolute_error >= report.mean_absolute_error
        assert 0 < report.relative_l2_error < 1
        assert reconstructed.shape == (8, 128)
        assert quantized.num_parameters == 1024

    def test_measure_on_an_all_zero_tensor_has_no_relative_error(self):
        manager = QuantizationManager(PrecisionType.INT8, grouped_config())
        report, _quantized, _reconstructed = manager.measure(
            "zeros", torch.zeros(4, 32)
        )
        assert report.relative_l2_error == 0.0
        assert report.mean_absolute_error == 0.0

    def test_measure_records_padding(self):
        manager = QuantizationManager(PrecisionType.INT8, grouped_config(32))
        report, _quantized, _reconstructed = manager.measure(
            "odd", torch.randn(3, 10)
        )
        assert report.padding_elements > 0

    def test_the_legacy_policy_reports_per_tensor(self):
        manager = QuantizationManager(PrecisionType.INT8)
        report, quantized, _reconstructed = manager.measure(
            "legacy", torch.randn(4, 32)
        )
        assert report.granularity == "per_tensor"
        assert report.group_size is None
        assert report.num_groups == 1
        assert quantized.layout is None


# ---------------------------------------------------------------------------
# Whole modules
# ---------------------------------------------------------------------------

class TestModules:

    def test_only_matrices_are_quantized(self):
        report = QuantizationManager(
            PrecisionType.INT8, grouped_config()
        ).quantize_module(toy_model())

        assert [weight.name for weight in report.weights] == [
            "0.weight",
            "2.weight",
        ]
        skipped = [name for name, _reason in report.skipped]
        assert skipped == ["0.bias", "1.weight", "1.bias", "2.bias"]

    def test_the_skip_reason_names_the_dimensionality(self):
        report = QuantizationManager(PrecisionType.INT8).quantize_module(
            toy_model()
        )
        reasons = dict(report.skipped)
        assert "1-D" in reasons["0.bias"]

    def test_the_matrix_threshold_is_configurable(self):
        report = QuantizationManager(PrecisionType.INT8).quantize_module(
            toy_model(), minimum_dimensions=1
        )
        assert len(report.weights) == 6
        assert report.skipped == ()

    def test_the_default_threshold_is_two_dimensions(self):
        assert DEFAULT_MINIMUM_DIMENSIONS == 2

    def test_payloads_are_kept_when_not_writing_back(self):
        model = toy_model()
        before = model[0].weight.data.clone()

        report = QuantizationManager(
            PrecisionType.INT4, grouped_config(64)
        ).quantize_module(model, write_back=False)

        assert report.stores_compressed_weights is True
        assert set(report.payloads) == {"0.weight", "2.weight"}
        assert torch.equal(model[0].weight.data, before)

    def test_write_back_replaces_the_weights_and_keeps_no_payload(self):
        model = toy_model()
        before = model[0].weight.data.clone()

        report = QuantizationManager(
            PrecisionType.INT4, grouped_config(64)
        ).quantize_module(model, write_back=True)

        assert report.stores_compressed_weights is False
        assert report.payloads == {}
        assert not torch.equal(model[0].weight.data, before)

    def test_write_back_keeps_the_original_dtype_and_shape(self):
        """Simulation: the weights stay full width, so nothing is saved."""
        model = toy_model()
        shape = model[0].weight.shape

        QuantizationManager(PrecisionType.INT4, grouped_config()).quantize_module(
            model, write_back=True
        )

        assert model[0].weight.shape == shape
        assert model[0].weight.dtype is torch.float32

    def test_write_back_leaves_the_skipped_weights_alone(self):
        model = toy_model()
        before = model[0].bias.data.clone()

        QuantizationManager(PrecisionType.INT4, grouped_config()).quantize_module(
            model, write_back=True
        )

        assert torch.equal(model[0].bias.data, before)

    def test_the_totals_add_up(self):
        report = QuantizationManager(
            PrecisionType.INT4, grouped_config(64)
        ).quantize_module(toy_model())

        assert report.num_parameters == sum(
            weight.num_parameters for weight in report.weights
        )
        assert report.total_memory_bytes == sum(
            weight.total_memory_bytes for weight in report.weights
        )
        assert report.compression_ratio == pytest.approx(
            report.original_memory_bytes / report.total_memory_bytes
        )

    def test_effective_bits_per_weight(self):
        report = QuantizationManager(
            PrecisionType.INT4, grouped_config(64)
        ).quantize_module(toy_model())

        # 4 bits of payload plus one float32 scale per 64 weights.
        assert report.effective_bits_per_weight == pytest.approx(4.5)

    def test_the_policy_is_echoed_on_the_report(self):
        report = QuantizationManager(
            PrecisionType.NF4, grouped_config(128)
        ).quantize_module(toy_model())

        assert report.precision == "nf4"
        assert report.granularity == "per_group"
        assert report.group_size == 128

    def test_an_unsupported_device_skips_rather_than_fails(self, monkeypatch):
        manager = QuantizationManager(PrecisionType.INT8)

        monkeypatch.setattr(
            manager,
            "unsupported_reason",
            lambda device: "no backend support",
        )

        report = manager.quantize_module(toy_model())

        assert report.weights == ()
        assert all(reason for _name, reason in report.skipped)
        assert "no backend support" in dict(report.skipped)["0.weight"]

    def test_a_module_with_no_matrices_reports_nothing(self):
        module = torch.nn.LayerNorm(16)
        report = QuantizationManager(PrecisionType.INT8).quantize_module(module)
        assert report.weights == ()
        assert report.stores_compressed_weights is False

    def test_quantizing_runs_without_gradients(self):
        model = toy_model()
        report = QuantizationManager(
            PrecisionType.INT8, grouped_config()
        ).quantize_module(model, write_back=True)
        assert report.weights
        assert model[0].weight.grad is None


class TestEmptyReport:

    def test_an_empty_report_divides_by_nothing(self):
        report = ModuleReport(
            precision="int8", granularity="per_tensor", group_size=None
        )
        assert report.num_parameters == 0
        assert report.total_memory_bytes == 0
        assert report.compression_ratio == 0.0
        assert report.effective_bits_per_weight == 0.0


# ---------------------------------------------------------------------------
# Loader surface
# ---------------------------------------------------------------------------

class TestLoaderPropagation:

    def test_loaded_model_carries_an_optional_report(self):
        names = [field.name for field in dataclasses.fields(LoadedModel)]
        assert names[-1] == "quantization"

    def test_the_field_defaults_to_none(self):
        field = next(
            item
            for item in dataclasses.fields(LoadedModel)
            if item.name == "quantization"
        )
        assert field.default is None

    def test_load_accepts_a_quantization_policy(self):
        import inspect

        from custom_lllm_infereence_engine.engine.model.loader import ModelLoader

        signature = inspect.signature(ModelLoader.load)
        parameter = signature.parameters["quantization"]
        assert parameter.default is None

    def test_a_report_can_be_attached_to_a_loaded_model(self):
        """What load() does with the manager's output."""
        model = toy_model()
        report = QuantizationManager(
            PrecisionType.INT8, grouped_config()
        ).quantize_module(model, write_back=True)

        loaded = LoadedModel(
            model=model,
            config=None,
            device=CPU,
            precision=PrecisionType.FP32,
            parameter_count=sum(p.numel() for p in model.parameters()),
            weight_memory_bytes=0,
            loading_time_seconds=0.0,
            quantization=report,
        )

        assert loaded.quantization is report
        assert loaded.quantization.stores_compressed_weights is False


# ---------------------------------------------------------------------------
# Granular layer paths the format classes do not reach
# ---------------------------------------------------------------------------

class TestGranularLayerEdges:

    def test_a_non_tensor_is_refused_on_the_granular_path(self):
        from custom_lllm_infereence_engine.engine.quantization.registry import (
            QuantizerRegistry,
        )

        quantizer = QuantizerRegistry.get(PrecisionType.INT8, grouped_config())

        with pytest.raises(TypeError, match="weights must be a torch.Tensor"):
            quantizer.quantize([1.0, 2.0])

    def test_fp8_without_its_dtype_falls_back_to_software_when_grouped(
        self, monkeypatch
    ):
        """The grouped path gets the same software fallback as the legacy one."""
        from custom_lllm_infereence_engine.engine.quantization.capabilities import (
            QuantizationCapabilities,
        )
        from custom_lllm_infereence_engine.engine.quantization.registry import (
            QuantizerRegistry,
        )

        weights = torch.randn(4, 32)

        native = QuantizerRegistry.get(PrecisionType.FP8_E4M3, grouped_config())
        expected = native.dequantize(native.quantize(weights))

        monkeypatch.delattr(torch, "float8_e4m3fn")
        QuantizationCapabilities.clear_cache()

        quantizer = QuantizerRegistry.get(PrecisionType.FP8_E4M3, grouped_config())
        quantized = quantizer.quantize(weights)

        assert quantized.data.dtype is torch.uint8
        assert torch.equal(quantizer.dequantize(quantized), expected)

    def test_a_float_format_with_no_dtype_and_no_codec_is_reported(self):
        """The error is still raised for a format that has no fallback.

        FP8 now supplies its own codec, so it no longer reaches this line.
        A FLOAT-mode format that declares neither a torch dtype nor an
        encoder has nothing to convert with, and says so.
        """

        class DtypelessFloat(GranularQuantizer):
            scaling_mode = ScalingMode.FLOAT
            float_storage_dtype = None
            float_range_max = 448.0

            def __init__(self):
                super().__init__(PrecisionType.FP8_E4M3, grouped_config())

            def _quantize(self, weights):
                raise AssertionError("not reached")

        with pytest.raises(RuntimeError, match="unsupported by this PyTorch"):
            DtypelessFloat().quantize(torch.randn(4, 32))

    def test_a_codebook_format_without_a_decode_hook_is_reported(self):
        class EncodeOnly(GranularQuantizer):
            scaling_mode = ScalingMode.CODEBOOK
            codebook_max = 1.0

            def __init__(self):
                super().__init__(PrecisionType.NF4, grouped_config())

            def _quantize(self, weights):
                raise AssertionError("not reached")

            def _encode_codes(self, normalized):
                return torch.zeros_like(normalized)

        quantizer = EncodeOnly()
        quantized = quantizer.quantize(torch.randn(4, 32))

        with pytest.raises(NotImplementedError, match="_decode_codes"):
            quantizer.dequantize(quantized)

    def test_a_format_with_no_integer_range_keeps_the_input_dtype(self):
        from custom_lllm_infereence_engine.engine.quantization.registry import (
            QuantizerRegistry,
        )

        quantizer = QuantizerRegistry.get(PrecisionType.NF4, grouped_config())

        assert quantizer.quant_max is None
        assert quantizer._compute_dtype(torch.zeros(1, 1)) is torch.float32

    def test_int32_stays_in_float32_on_mps(self):
        """MPS has no float64, so the wider rounding is unavailable there."""
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        from custom_lllm_infereence_engine.engine.quantization.registry import (
            QuantizerRegistry,
        )

        quantizer = QuantizerRegistry.get(PrecisionType.INT32, grouped_config())
        on_mps = torch.zeros(1, 1, device="mps")

        assert quantizer._compute_dtype(on_mps) is torch.float32
        assert quantizer._compute_dtype(torch.zeros(1, 1)) is torch.float64
