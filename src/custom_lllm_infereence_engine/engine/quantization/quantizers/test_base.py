"""100% statement + branch coverage for quantizers.base.

BaseQuantizer is abstract, so the paths are driven through small concrete
stubs, one per (scale, zero_point) combination its dequantize() handles.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.quantizers.base import (
    BaseQuantizer,
    TemplateQuantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)

SCALE = 2.0
ZERO_POINT = 3.0


class PassthroughQuantizer(TemplateQuantizer):
    """Neither scale nor zero point."""

    def __init__(self, precision=PrecisionType.FP32):
        super().__init__(precision)
        self.seen = None

    def _quantize(self, weights):
        self.seen = weights
        return weights, None, None


class SymmetricStubQuantizer(TemplateQuantizer):
    """Scale only, as the integer symmetric quantizers produce."""

    def __init__(self):
        super().__init__(PrecisionType.INT8)

    def _quantize(self, weights):
        scale = torch.tensor(SCALE)
        return weights / scale, scale, None


class AffineStubQuantizer(TemplateQuantizer):
    """Scale and zero point, as affine_quantize produces."""

    def __init__(self):
        super().__init__(PrecisionType.UINT8)

    def _quantize(self, weights):
        scale = torch.tensor(SCALE)
        zero_point = torch.tensor(ZERO_POINT)
        return weights / scale + zero_point, scale, zero_point


class ShiftOnlyQuantizer(TemplateQuantizer):
    """Zero point without a scale."""

    def __init__(self):
        super().__init__(PrecisionType.UINT8)

    def _quantize(self, weights):
        zero_point = torch.tensor(ZERO_POINT)
        return weights + zero_point, None, zero_point


class DelegatingQuantizer(TemplateQuantizer):
    """Calls the abstract implementation, which is defined but does nothing."""

    def __init__(self):
        super().__init__(PrecisionType.FP32)

    def _quantize(self, weights):
        assert super()._quantize(weights) is None
        return weights, None, None


class TestAbstractContract:

    def test_the_interface_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            BaseQuantizer(PrecisionType.FP32)

    def test_the_template_layer_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            TemplateQuantizer(PrecisionType.FP32)

    def test_the_interface_is_quantize_and_dequantize(self):
        assert BaseQuantizer.__abstractmethods__ == frozenset(
            {"quantize", "dequantize"}
        )

    def test_the_template_layer_only_asks_for_the_encoding(self):
        assert TemplateQuantizer.__abstractmethods__ == frozenset({"_quantize"})

    def test_the_template_layer_satisfies_the_interface(self):
        assert issubclass(TemplateQuantizer, BaseQuantizer)

    def test_a_direct_subclass_must_implement_both_methods(self):
        class Incomplete(BaseQuantizer):
            pass

        with pytest.raises(TypeError):
            Incomplete(PrecisionType.FP32)

        class QuantizeOnly(BaseQuantizer):
            def quantize(self, weights):
                """Never called: dequantize is still missing."""

        with pytest.raises(TypeError):
            QuantizeOnly(PrecisionType.FP32)

    def test_a_template_subclass_must_implement_the_encoding(self):
        class Incomplete(TemplateQuantizer):
            pass

        with pytest.raises(TypeError):
            Incomplete(PrecisionType.FP32)

    def test_a_format_may_implement_the_interface_directly(self):
        """The template layer is a convenience, not a requirement."""

        class Custom(BaseQuantizer):
            def quantize(self, weights):
                return "encoded"

            def dequantize(self, quantized):
                return "decoded"

        custom = Custom(PrecisionType.FP32)
        assert isinstance(custom, BaseQuantizer)
        assert custom.quantize(None) == "encoded"
        assert custom.dequantize(None) == "decoded"

    def test_stores_the_precision(self):
        assert PassthroughQuantizer(PrecisionType.FP16).precision is PrecisionType.FP16

    def test_the_abstract_body_returns_none(self):
        """A subclass may call up into it; it is a no-op placeholder."""
        quantized = DelegatingQuantizer().quantize(torch.ones(4))
        assert quantized.scale is None


class DtypelessQuantizer(TemplateQuantizer):
    """A precision with no torch dtype and no storage override."""

    def __init__(self):
        super().__init__(PrecisionType.NF4)

    def _quantize(self, weights):
        return weights, None, None


class TestCapabilityHooks:

    def test_a_native_format_requires_its_own_dtype(self):
        assert PassthroughQuantizer(PrecisionType.FP16).required_dtypes() == (
            "float16",
        )

    def test_each_fp8_variant_requires_its_own_dtype(self):
        assert PassthroughQuantizer(PrecisionType.FP8_E5M2).required_dtypes() == (
            "float8_e5m2",
        )

    def test_a_storage_override_wins(self):
        class Packed(PassthroughQuantizer):
            storage_dtype_names = ("uint8", "int16")

        assert Packed(PrecisionType.FP16).required_dtypes() == ("uint8", "int16")

    def test_a_dtypeless_precision_requires_nothing(self):
        """NF4 has no torch dtype, so without an override there is nothing
        to probe and the format is trivially available."""
        quantizer = DtypelessQuantizer()
        assert quantizer.required_dtypes() == ()
        assert quantizer.is_supported(torch.device("cpu")) is True
        assert quantizer.unsupported_reason(torch.device("cpu")) is None

    def test_a_dtypeless_quantizer_still_round_trips(self):
        quantizer = DtypelessQuantizer()
        weights = torch.randn(3, 4)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.allclose(result, weights)

    def test_a_supported_format_reports_no_reason(self):
        quantizer = PassthroughQuantizer(PrecisionType.FP32)
        assert quantizer.unsupported_reason(torch.device("cpu")) is None
        assert quantizer.is_supported(torch.device("cpu")) is True

    def test_an_unavailable_dtype_is_reported(self):
        class Imaginary(PassthroughQuantizer):
            storage_dtype_names = ("float9_e3m5",)

        quantizer = Imaginary(PrecisionType.FP32)
        assert quantizer.is_supported(torch.device("cpu")) is False
        assert "float9_e3m5" in quantizer.unsupported_reason(torch.device("cpu"))

    def test_the_default_implementation_is_native(self):
        assert PassthroughQuantizer().implementation == "native"


class TestQuantizeGuards:

    @pytest.mark.parametrize(
        "weights", [1.0, [1.0, 2.0], "tensor", None, (1, 2), {"a": 1}]
    )
    def test_non_tensor_input_rejected(self, weights):
        with pytest.raises(TypeError, match="weights must be a torch.Tensor"):
            PassthroughQuantizer().quantize(weights)

    @pytest.mark.parametrize(
        "weights",
        [torch.empty(0), torch.zeros(0, 5), torch.empty(0, 0), torch.empty(3, 0)],
    )
    def test_empty_input_rejected(self, weights):
        with pytest.raises(ValueError, match="Cannot quantize an empty tensor"):
            PassthroughQuantizer().quantize(weights)

    def test_the_type_check_runs_before_the_empty_check(self):
        with pytest.raises(TypeError):
            PassthroughQuantizer().quantize([])

    def test_a_single_element_tensor_is_accepted(self):
        quantized = PassthroughQuantizer().quantize(torch.ones(1))
        assert quantized.num_parameters == 1


class TestQuantize:

    def test_records_the_original_shape_and_dtype(self):
        weights = torch.randn(3, 5, dtype=torch.float64)
        quantized = PassthroughQuantizer().quantize(weights)
        assert quantized.original_shape == torch.Size([3, 5])
        assert quantized.original_dtype is torch.float64

    def test_carries_the_quantizer_precision(self):
        quantized = PassthroughQuantizer(PrecisionType.BF16).quantize(torch.ones(4))
        assert quantized.precision is PrecisionType.BF16

    @pytest.mark.parametrize(
        "dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16]
    )
    def test_the_implementation_always_receives_float32(self, dtype):
        quantizer = PassthroughQuantizer()
        quantizer.quantize(torch.ones(4, dtype=dtype))
        assert quantizer.seen.dtype is torch.float32

    def test_returns_a_quantized_tensor(self):
        quantized = PassthroughQuantizer().quantize(torch.ones(4))
        assert isinstance(quantized, QuantizedTensor)

    def test_passes_the_scale_and_zero_point_through(self):
        quantized = AffineStubQuantizer().quantize(torch.ones(4))
        assert quantized.scale.item() == SCALE
        assert quantized.zero_point.item() == ZERO_POINT

    def test_leaves_metadata_unset_when_the_implementation_does(self):
        quantized = PassthroughQuantizer().quantize(torch.ones(4))
        assert quantized.scale is None
        assert quantized.zero_point is None

    def test_the_original_tensor_is_not_modified(self):
        weights = torch.randn(4)
        before = weights.clone()
        SymmetricStubQuantizer().quantize(weights)
        assert torch.equal(weights, before)


class TestDequantize:

    def test_passthrough_round_trip(self):
        weights = torch.randn(3, 5)
        quantizer = PassthroughQuantizer()
        assert torch.allclose(
            quantizer.dequantize(quantizer.quantize(weights)), weights
        )

    def test_scale_only_round_trip(self):
        weights = torch.randn(3, 5)
        quantizer = SymmetricStubQuantizer()
        assert torch.allclose(
            quantizer.dequantize(quantizer.quantize(weights)), weights
        )

    def test_scale_and_zero_point_round_trip(self):
        weights = torch.randn(3, 5)
        quantizer = AffineStubQuantizer()
        assert torch.allclose(
            quantizer.dequantize(quantizer.quantize(weights)), weights, atol=1e-6
        )

    def test_zero_point_only_round_trip(self):
        weights = torch.randn(3, 5)
        quantizer = ShiftOnlyQuantizer()
        assert torch.allclose(
            quantizer.dequantize(quantizer.quantize(weights)), weights
        )

    def test_the_zero_point_is_subtracted_before_rescaling(self):
        """Regression: multiplying first and adding the zero point made the
        unsigned quantizers reconstruct garbage."""
        quantized = QuantizedTensor(
            data=torch.tensor([5.0]),
            scale=torch.tensor(2.0),
            precision=PrecisionType.UINT8,
            original_shape=torch.Size([1]),
            original_dtype=torch.float32,
            zero_point=torch.tensor(3.0),
        )
        result = PassthroughQuantizer().dequantize(quantized)
        assert result.item() == pytest.approx((5.0 - 3.0) * 2.0)

    def test_restores_the_original_shape(self):
        quantized = QuantizedTensor(
            data=torch.arange(12).float(),
            scale=None,
            precision=PrecisionType.FP32,
            original_shape=torch.Size([3, 4]),
            original_dtype=torch.float32,
        )
        assert PassthroughQuantizer().dequantize(quantized).shape == (3, 4)

    @pytest.mark.parametrize(
        "dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16]
    )
    def test_restores_the_original_dtype(self, dtype):
        quantized = QuantizedTensor(
            data=torch.ones(4),
            scale=None,
            precision=PrecisionType.FP32,
            original_shape=torch.Size([4]),
            original_dtype=dtype,
        )
        assert PassthroughQuantizer().dequantize(quantized).dtype is dtype

    def test_promotes_an_integer_payload_to_float_before_scaling(self):
        quantized = QuantizedTensor(
            data=torch.tensor([3], dtype=torch.int8),
            scale=torch.tensor(0.5),
            precision=PrecisionType.INT8,
            original_shape=torch.Size([1]),
            original_dtype=torch.float32,
        )
        assert PassthroughQuantizer().dequantize(quantized).item() == pytest.approx(1.5)

    def test_broadcasts_a_per_block_scale(self):
        quantized = QuantizedTensor(
            data=torch.ones(2, 3),
            scale=torch.tensor([[1.0], [2.0]]),
            precision=PrecisionType.NF4,
            original_shape=torch.Size([2, 3]),
            original_dtype=torch.float32,
        )
        result = PassthroughQuantizer().dequantize(quantized)
        assert result[0].tolist() == [1.0, 1.0, 1.0]
        assert result[1].tolist() == [2.0, 2.0, 2.0]


class TestCalculateError:

    def test_identical_tensors_have_no_error(self):
        weights = torch.randn(10)
        errors = PassthroughQuantizer().calculate_error(weights, weights.clone())
        assert errors == {"mean_error": 0.0, "max_error": 0.0, "mse": 0.0}

    def test_known_errors(self):
        original = torch.tensor([0.0, 0.0])
        reconstructed = torch.tensor([1.0, -3.0])
        errors = PassthroughQuantizer().calculate_error(original, reconstructed)
        assert errors["mean_error"] == pytest.approx(2.0)
        assert errors["max_error"] == pytest.approx(3.0)
        assert errors["mse"] == pytest.approx(5.0)

    def test_keys(self):
        errors = PassthroughQuantizer().calculate_error(torch.ones(2), torch.ones(2))
        assert set(errors) == {"mean_error", "max_error", "mse"}

    def test_values_are_python_floats(self):
        errors = PassthroughQuantizer().calculate_error(torch.ones(2), torch.zeros(2))
        assert all(isinstance(value, float) for value in errors.values())

    def test_error_is_symmetric_in_its_arguments(self):
        a, b = torch.randn(10), torch.randn(10)
        quantizer = PassthroughQuantizer()
        assert quantizer.calculate_error(a, b) == quantizer.calculate_error(b, a)

    def test_handles_reduced_precision_inputs(self):
        original = torch.ones(4, dtype=torch.float16)
        reconstructed = torch.zeros(4, dtype=torch.bfloat16)
        errors = PassthroughQuantizer().calculate_error(original, reconstructed)
        assert errors["mean_error"] == pytest.approx(1.0)

    def test_mse_is_not_the_mean_error_squared(self):
        original = torch.tensor([0.0, 0.0])
        reconstructed = torch.tensor([0.0, 4.0])
        errors = PassthroughQuantizer().calculate_error(original, reconstructed)
        assert errors["mean_error"] == pytest.approx(2.0)
        assert errors["mse"] == pytest.approx(8.0)


class TestEvaluate:

    def test_report_keys(self):
        quantizer = SymmetricStubQuantizer()
        weights = torch.randn(4, 4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert set(report) == {
            "precision",
            "implementation",
            "dtype",
            "original_memory",
            "data_memory",
            "metadata_memory",
            "total_memory",
            "compression_ratio",
            "memory_reduction",
            "mean_error",
            "max_error",
            "mse",
            "reconstructed",
        }

    def test_precision_is_the_enum_value(self):
        quantizer = PassthroughQuantizer(PrecisionType.BF16)
        weights = torch.ones(4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert report["precision"] == "bf16"
        assert isinstance(report["precision"], str)
        assert report["implementation"] == "native"

    def test_dtype_is_stringified(self):
        quantizer = PassthroughQuantizer()
        weights = torch.ones(4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert report["dtype"] == "torch.float32"

    def test_memory_figures_mirror_the_quantized_tensor(self):
        quantizer = SymmetricStubQuantizer()
        weights = torch.randn(4, 4)
        quantized = quantizer.quantize(weights)
        report = quantizer.evaluate(weights, quantized)
        assert report["original_memory"] == quantized.original_memory_bytes
        assert report["data_memory"] == quantized.data_memory_bytes
        assert report["metadata_memory"] == quantized.metadata_memory_bytes
        assert report["total_memory"] == quantized.total_memory_bytes
        assert report["compression_ratio"] == quantized.compression_ratio
        assert report["memory_reduction"] == quantized.memory_reduction_percentage

    def test_reconstructed_matches_dequantize(self):
        quantizer = SymmetricStubQuantizer()
        weights = torch.randn(4, 4)
        quantized = quantizer.quantize(weights)
        report = quantizer.evaluate(weights, quantized)
        assert torch.equal(report["reconstructed"], quantizer.dequantize(quantized))

    def test_a_lossless_quantizer_reports_no_error(self):
        quantizer = PassthroughQuantizer()
        weights = torch.randn(4, 4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert report["mean_error"] == 0.0
        assert report["max_error"] == 0.0

    def test_reconstructed_keeps_the_original_shape(self):
        quantizer = SymmetricStubQuantizer()
        weights = torch.randn(2, 3, 4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert report["reconstructed"].shape == weights.shape

    def test_errors_are_merged_in_not_nested(self):
        quantizer = PassthroughQuantizer()
        weights = torch.ones(4)
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert "errors" not in report
        assert "mse" in report


class TestBackendReportingDefaults:
    """The hooks a format overrides when it has more than one backend."""

    def test_a_native_format_reports_no_software_conversion(self):
        assert PassthroughQuantizer().has_software_conversion is False

    def test_implementation_for_a_device_defaults_to_the_class_answer(self):
        quantizer = PassthroughQuantizer()

        assert quantizer.implementation_for(torch.device("cpu")) == (
            quantizer.implementation
        )

    def test_native_acceleration_is_never_claimed(self):
        assert PassthroughQuantizer().native_acceleration(
            torch.device("cpu")
        ) is None

    def test_an_emulated_format_reports_software_conversion(self):
        class Emulated(PassthroughQuantizer):
            implementation = "emulated"

        assert Emulated().has_software_conversion is True
        assert Emulated().implementation_for(torch.device("cpu")) == "emulated"
