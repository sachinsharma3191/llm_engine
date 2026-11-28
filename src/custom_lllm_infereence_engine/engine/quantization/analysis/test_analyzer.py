"""Coverage for analysis.analyzer and analysis.report."""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    ErrorMetrics,
    MemoryMetrics,
    QuantizationAnalysisReport,
    QuantizationAnalyzer,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

ALL_PRECISIONS = list(PrecisionType)
PRECISION_IDS = [precision.value for precision in ALL_PRECISIONS]

# (format, source dtype) pairs whose round trip only ever widens, so the
# reconstruction is bit-identical to the source. Every other format rounds
# its codes, and its error is covered by the magnitude tests instead.
LOSSLESS_ROUND_TRIPS = [
    (PrecisionType.FP32, torch.float16),
    (PrecisionType.FP32, torch.bfloat16),
    (PrecisionType.FP32, torch.float32),
    (PrecisionType.FP64, torch.float16),
    (PrecisionType.FP64, torch.bfloat16),
    (PrecisionType.FP64, torch.float32),
    (PrecisionType.FP64, torch.float64),
]

LOSSLESS_ROUND_TRIP_IDS = [
    f"{precision.value}_from_{str(dtype).removeprefix('torch.')}"
    for precision, dtype in LOSSLESS_ROUND_TRIPS
]

# The pair left out above, asserted lossy so the exclusion is tested.
LOSSY_NARROWING_ROUND_TRIPS = [
    (PrecisionType.FP32, torch.float64),
]

LOSSY_NARROWING_IDS = [
    f"{precision.value}_from_{str(dtype).removeprefix('torch.')}"
    for precision, dtype in LOSSY_NARROWING_ROUND_TRIPS
]

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


class CountingQuantizer:
    """Wraps a quantizer and counts how often it is asked to decode."""

    def __init__(self, inner):
        self.inner = inner
        self.dequantize_calls = 0

    def quantize(self, weights):
        return self.inner.quantize(weights)

    def dequantize(self, quantized):
        self.dequantize_calls += 1
        return self.inner.dequantize(quantized)


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return torch.randn(8, 128)


def grouped(group_size=64):
    return QuantizationConfig(granularity=PER_GROUP, group_size=group_size)


# ---------------------------------------------------------------------------
# Error-only analysis
# ---------------------------------------------------------------------------

class TestErrorOnly:

    def test_analyze_error_returns_metrics(self):
        metrics = QuantizationAnalyzer.analyze_error(
            torch.tensor([3.0, 4.0]), torch.tensor([6.0, 8.0])
        )
        assert isinstance(metrics, ErrorMetrics)
        assert metrics.mean_absolute_error == pytest.approx(3.5)
        assert metrics.cosine_similarity == pytest.approx(1.0)

    def test_error_only_needs_no_quantization(self, weights):
        report = QuantizationAnalyzer.error_only_report(
            weights, weights + 0.01
        )
        assert report.is_error_only is True
        assert report.memory is None
        assert report.quantization_precision is None
        assert report.quantization_granularity is None
        assert report.group_size is None

    def test_error_only_still_records_the_tensor(self, weights):
        report = QuantizationAnalyzer.error_only_report(weights, weights)
        assert report.original_shape == (8, 128)
        assert report.original_dtype is torch.float32
        assert report.device == weights.device
        assert report.number_of_weights == 1024

    def test_error_only_summary_omits_the_memory_section(self, weights):
        report = QuantizationAnalyzer.error_only_report(
            weights, weights + 0.1
        )
        summary = report.summary()
        assert "error-only" in summary
        assert "bits/weight" not in summary

    def test_error_only_validation_still_applies(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            QuantizationAnalyzer.analyze_error(torch.ones(4), torch.ones(5))


# ---------------------------------------------------------------------------
# Memory-only analysis
# ---------------------------------------------------------------------------

class TestMemoryOnly:

    def test_analyze_memory_reconstructs_nothing(self, weights):
        quantizer = CountingQuantizer(
            QuantizerRegistry.get(PrecisionType.INT4, grouped())
        )
        quantized = quantizer.quantize(weights)

        metrics = QuantizationAnalyzer.analyze_memory(quantized)

        assert isinstance(metrics, MemoryMetrics)
        assert quantizer.dequantize_calls == 0
        assert metrics.total_quantized_memory_bytes == 576


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

class TestFullAnalysis:

    def test_a_supplied_reconstruction_is_not_recomputed(self, weights):
        """The whole point of accepting one: no payload is decoded twice."""
        quantizer = CountingQuantizer(
            QuantizerRegistry.get(PrecisionType.INT8, grouped())
        )
        quantized = quantizer.quantize(weights)
        reconstructed = quantizer.dequantize(quantized)
        assert quantizer.dequantize_calls == 1

        QuantizationAnalyzer.analyze(
            weights, quantized, reconstructed=reconstructed
        )

        assert quantizer.dequantize_calls == 1

    def test_a_dequantizer_is_used_when_no_reconstruction_is_given(
        self, weights
    ):
        quantizer = CountingQuantizer(
            QuantizerRegistry.get(PrecisionType.INT8, grouped())
        )
        quantized = quantizer.quantize(weights)

        report = QuantizationAnalyzer.analyze(
            weights, quantized, dequantizer=quantizer
        )

        assert quantizer.dequantize_calls == 1
        assert report.memory is not None

    def test_one_of_the_two_is_required(self, weights):
        quantized = QuantizerRegistry.get(PrecisionType.INT8).quantize(weights)
        with pytest.raises(ValueError, match="reconstructed tensor or a dequantizer"):
            QuantizationAnalyzer.analyze(weights, quantized)

    @pytest.mark.parametrize("value", [None, 1.0, torch.ones(4)])
    def test_a_non_quantized_payload_is_refused(self, value, weights):
        with pytest.raises(TypeError, match="must be a QuantizedTensor"):
            QuantizationAnalyzer.analyze(
                weights, value, reconstructed=weights
            )

    def test_the_report_carries_both_sections(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, grouped())
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert isinstance(report, QuantizationAnalysisReport)
        assert isinstance(report.error, ErrorMetrics)
        assert isinstance(report.memory, MemoryMetrics)
        assert report.is_error_only is False

    def test_the_policy_is_recorded(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.NF4, grouped(32))
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.quantization_precision == "nf4"
        assert report.quantization_granularity == "per_group"
        assert report.group_size == 32

    def test_a_legacy_payload_reports_per_tensor(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.quantization_granularity == "per_tensor"
        assert report.group_size is None

    def test_per_channel_is_recorded(self, weights):
        quantizer = QuantizerRegistry.get(
            PrecisionType.INT8, QuantizationConfig(granularity=PER_CHANNEL)
        )
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.quantization_granularity == "per_channel"
        assert report.group_size == 128

    def test_the_source_tensor_is_described(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.original_shape == (8, 128)
        assert report.original_dtype is torch.float32
        assert report.number_of_weights == 1024

    def test_a_scalar_source_is_described(self):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        report = QuantizationAnalyzer.analyze_round_trip(
            torch.tensor(1.5), quantizer
        )
        assert report.original_shape == ()
        assert report.number_of_weights == 1


# ---------------------------------------------------------------------------
# Every format
# ---------------------------------------------------------------------------

class TestEveryFormat:

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_the_legacy_path_analyses(self, precision, weights):
        quantizer = QuantizerRegistry.get(precision)
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.quantization_precision == precision.value
        assert report.memory.number_of_weights == 1024
        assert math.isfinite(report.error.relative_l2_error)

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_cosine_similarity_is_high_for_a_real_format(
        self, precision, weights
    ):
        """Every format preserves direction even when it loses magnitude."""
        quantizer = QuantizerRegistry.get(precision)
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)
        assert report.error.cosine_similarity > 0.9

    @pytest.mark.parametrize(
        ("precision", "source_dtype"),
        LOSSLESS_ROUND_TRIPS,
        ids=LOSSLESS_ROUND_TRIP_IDS,
    )
    def test_a_lossless_format_reports_no_error(
        self, precision, source_dtype, weights
    ):
        """A round trip that only ever widens must report exactly zero error.

        Parametrized over the (format, source dtype) pairs that are lossless
        by construction rather than over every format with a skip for the
        fourteen that are not: a format whose codes throw bits away belongs
        in the error-magnitude tests, not here. float64 -> FP32 is excluded
        deliberately and asserted lossy by the test below, because it
        narrows.
        """

        source = weights.to(source_dtype)

        quantizer = QuantizerRegistry.get(precision)

        reason = quantizer.unsupported_reason(source.device)

        if reason is not None:
            pytest.skip(reason)

        report = QuantizationAnalyzer.analyze_round_trip(source, quantizer)

        assert report.error.is_exact is True
        assert report.error.relative_l2_error == 0.0
        assert report.error.mean_absolute_error == 0.0
        assert report.error.max_absolute_error == 0.0
        assert report.error.cosine_similarity == pytest.approx(1.0)
        assert report.original_dtype is source_dtype

    @pytest.mark.parametrize(
        ("precision", "source_dtype"),
        LOSSY_NARROWING_ROUND_TRIPS,
        ids=LOSSY_NARROWING_IDS,
    )
    def test_a_narrowing_round_trip_is_not_exact(
        self, precision, source_dtype, weights
    ):
        """The counterpart: a format narrower than its source loses bits.

        Guards the pairs deliberately left out of the lossless set, so the
        exclusion is asserted rather than assumed.
        """

        source = torch.randn(8, 128, dtype=torch.float64).to(source_dtype)

        quantizer = QuantizerRegistry.get(precision)

        reason = quantizer.unsupported_reason(source.device)

        if reason is not None:
            pytest.skip(reason)

        report = QuantizationAnalyzer.analyze_round_trip(source, quantizer)

        assert report.error.is_exact is False
        assert report.error.relative_l2_error > 0.0

    @pytest.mark.parametrize(
        "precision",
        [p for p in ALL_PRECISIONS if QuantizerRegistry.supports_granularity(p)],
        ids=[
            p.value
            for p in ALL_PRECISIONS
            if QuantizerRegistry.supports_granularity(p)
        ],
    )
    @pytest.mark.parametrize(
        "config",
        [
            QuantizationConfig(granularity=PER_TENSOR),
            QuantizationConfig(granularity=PER_CHANNEL),
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
        ],
        ids=["per_tensor", "per_channel", "group_32"],
    )
    def test_every_granularity_analyses(self, precision, config, weights):
        quantizer = QuantizerRegistry.get(precision, config)
        report = QuantizationAnalyzer.analyze_round_trip(weights, quantizer)

        assert report.quantization_granularity == config.granularity.value
        assert report.memory.number_of_groups >= 1
        assert math.isfinite(report.error.mean_absolute_error)


# ---------------------------------------------------------------------------
# Manager integration
# ---------------------------------------------------------------------------

class TestManagerIntegration:

    def test_the_manager_satisfies_the_dequantizer_protocol(self, weights):
        manager = QuantizationManager(PrecisionType.INT4, grouped())
        quantized = manager.quantize(weights)

        report = QuantizationAnalyzer.analyze(
            weights, quantized, dequantizer=manager
        )

        assert report.quantization_precision == "int4"

    def test_a_round_trip_through_the_manager(self, weights):
        manager = QuantizationManager(PrecisionType.NF4, grouped(32))
        report = QuantizationAnalyzer.analyze_round_trip(weights, manager)
        assert report.quantization_precision == "nf4"
        assert report.group_size == 32

    def test_the_managers_weight_report_matches_a_direct_analysis(self, weights):
        """Both paths go through the same formulas, so they must agree."""
        manager = QuantizationManager(PrecisionType.INT4, grouped())

        weight_report, _quantized, _reconstructed = manager.measure(
            "layer", weights
        )
        analysis = QuantizationAnalyzer.analyze_round_trip(weights, manager)

        assert weight_report.mean_absolute_error == pytest.approx(
            analysis.error.mean_absolute_error
        )
        assert weight_report.relative_l2_error == pytest.approx(
            analysis.error.relative_l2_error
        )
        assert weight_report.mean_squared_error == pytest.approx(
            analysis.error.mean_squared_error
        )
        assert weight_report.effective_bits_per_weight == pytest.approx(
            analysis.memory.effective_bits_per_weight
        )
        assert weight_report.metadata_overhead_percentage == pytest.approx(
            analysis.memory.metadata_overhead_percentage
        )

    def test_the_manager_reports_the_q10_metrics(self, weights):
        manager = QuantizationManager(PrecisionType.INT8, grouped())
        report, _quantized, _reconstructed = manager.measure("layer", weights)

        assert report.root_mean_squared_error == pytest.approx(
            math.sqrt(report.mean_squared_error)
        )
        assert report.relative_l2_error_percentage == pytest.approx(
            report.relative_l2_error * 100
        )
        assert 0.9 < report.cosine_similarity <= 1.0
        assert report.effective_bits_per_weight > 0

    def test_the_base_quantizer_error_summary_agrees(self, weights):
        """calculate_error keeps its legacy keys but shares the formulas."""
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        quantized = quantizer.quantize(weights)
        reconstructed = quantizer.dequantize(quantized)

        legacy = quantizer.calculate_error(weights, reconstructed)
        metrics = QuantizationAnalyzer.analyze_error(weights, reconstructed)

        assert legacy["mean_error"] == pytest.approx(
            metrics.mean_absolute_error
        )
        assert legacy["max_error"] == pytest.approx(metrics.max_absolute_error)
        assert legacy["mse"] == pytest.approx(metrics.mean_squared_error)


# ---------------------------------------------------------------------------
# Report structure
# ---------------------------------------------------------------------------

class TestReport:

    def test_the_report_is_immutable(self, weights):
        report = QuantizationAnalyzer.error_only_report(weights, weights)
        with pytest.raises(Exception):
            report.device = None

    def test_the_summary_is_one_line(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, grouped())
        summary = QuantizationAnalyzer.analyze_round_trip(
            weights, quantizer
        ).summary()

        assert "\n" not in summary
        assert "int4" in summary
        assert "bits/weight" in summary
        assert "relL2" in summary

    def test_the_summary_reports_an_undefined_cosine(self):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        report = QuantizationAnalyzer.analyze_round_trip(
            torch.zeros(4, 32), quantizer
        )
        assert report.error.cosine_similarity is None
        assert "undefined" in report.summary()

    def test_the_number_of_weights_matches_the_shape(self):
        for shape in ((4,), (2, 3), (2, 3, 4)):
            report = QuantizationAnalyzer.error_only_report(
                torch.randn(shape), torch.randn(shape)
            )
            assert report.number_of_weights == torch.Size(shape).numel()


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

class TestDevices:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_analysis_runs_on_every_device(self, device):
        torch.manual_seed(0)
        tensor = torch.randn(8, 128, device=device)

        quantizer = QuantizerRegistry.get(PrecisionType.INT8, grouped())
        report = QuantizationAnalyzer.analyze_round_trip(tensor, quantizer)

        assert report.device.type == device.type
        assert report.memory.total_quantized_memory_bytes > 0
        assert math.isfinite(report.error.relative_l2_error)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_every_supported_format_analyses_on_every_device(
        self, precision, device
    ):
        reason = QuantizationCapabilities.get_unsupported_reason(
            precision, device
        )
        if reason is not None:
            pytest.skip(reason)

        torch.manual_seed(0)
        tensor = torch.randn(4, 64, device=device)

        quantizer = QuantizerRegistry.get(precision)
        report = QuantizationAnalyzer.analyze_round_trip(tensor, quantizer)

        assert report.quantization_precision == precision.value
        assert report.device.type == device.type

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_no_tensor_is_moved_off_its_device(self, device):
        torch.manual_seed(0)
        tensor = torch.randn(4, 64, device=device)

        quantizer = QuantizerRegistry.get(PrecisionType.INT4, grouped(32))
        quantized = quantizer.quantize(tensor)
        reconstructed = quantizer.dequantize(quantized)

        QuantizationAnalyzer.analyze(
            tensor, quantized, reconstructed=reconstructed
        )

        assert quantized.data.device.type == device.type
        assert reconstructed.device.type == device.type
