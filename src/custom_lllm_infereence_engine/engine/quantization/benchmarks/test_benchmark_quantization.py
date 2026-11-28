"""Coverage for the quantization benchmark.

The benchmark's job is to classify each case correctly, so these tests drive
the PASS / SKIPPED / FAILED paths directly rather than trusting a full run.
Iteration counts and tensor sizes are shrunk so the real timing code executes
in milliseconds.
"""

import math
from unittest.mock import MagicMock, patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_quantization as mod,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

CPU = torch.device("cpu")
MPS = torch.device("mps")
CUDA = torch.device("cuda")

FULL_RESULT = {
    "name": "int8",
    "implementation": "native",
    "dtype": "torch.int8",
    "data_memory": 1024,
    "metadata_memory": 4,
    "memory_bytes": 1028,
    "memory_mib": 1028 / mod.MIB,
    "original_memory": 4096,
    "compression": 3.98,
    "reduction": 74.9,
    "bits_per_weight": 8.03,
    "metadata_overhead": 0.39,
    "quantization_ms": 0.21,
    "dequantization_ms": 0.06,
    "mae": 0.009,
    "max_error": 0.019,
    "mse": 0.0001,
    "rmse": 0.011,
    "relative_l2": 0.011,
    "relative_l2_percentage": 1.1,
    "cosine_similarity": 0.9999,
}


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(mod, "WARMUP", 1)
    monkeypatch.setattr(mod, "ITERATIONS", 2)


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return torch.randn(8, 8)


class TestConfiguration:

    def test_statuses(self):
        assert mod.PASS == "PASS"
        assert mod.SKIPPED == "SKIPPED"
        assert mod.FAILED == "FAILED"

    def test_every_precision_is_benchmarked(self):
        assert mod.PRECISIONS == list(PrecisionType)
        assert len(mod.PRECISIONS) == 16

    def test_the_three_required_source_dtypes(self):
        assert mod.SOURCE_DTYPES == [
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ]

    def test_warmup_and_iteration_counts_are_set(self):
        assert mod.WARMUP >= 1
        assert mod.ITERATIONS > 1

    def test_mib_constant(self):
        assert mod.MIB == 1024**2


class TestSynchronize:

    def test_cuda_branch(self):
        with patch("torch.cuda.synchronize") as mock_cuda:
            mod.synchronize(CUDA)
        mock_cuda.assert_called_once_with(CUDA)

    def test_mps_branch(self):
        with patch("torch.mps.synchronize") as mock_mps:
            mod.synchronize(MPS)
        mock_mps.assert_called_once_with()

    def test_cpu_branch_delegates_to_the_device_manager(self):
        with patch.object(mod.DeviceManager, "synchronize") as mock_sync:
            mod.synchronize(CPU)
        mock_sync.assert_called_once_with(CPU)

    def test_cpu_is_otherwise_a_noop(self):
        assert mod.synchronize(CPU) is None


class TestBenchmarkOperation:

    def test_runs_warmup_then_measurements(self, fast):
        calls = []
        mod.benchmark_operation(lambda: calls.append(1), CPU)
        assert len(calls) == mod.WARMUP + mod.ITERATIONS

    def test_returns_a_positive_median_in_milliseconds(self, fast):
        elapsed = mod.benchmark_operation(
            lambda: torch.ones(256) @ torch.ones(256), CPU
        )
        assert elapsed > 0
        assert elapsed < 1000

    def test_synchronizes_around_every_measurement(self, fast):
        with patch.object(mod, "synchronize") as mock_sync:
            mod.benchmark_operation(lambda: None, CPU)
        # Once per warmup, then twice per timed iteration.
        assert mock_sync.call_count == mod.WARMUP + 2 * mod.ITERATIONS

    def test_an_error_in_the_operation_propagates(self, fast):
        with pytest.raises(RuntimeError, match="boom"):
            mod.benchmark_operation(MagicMock(side_effect=RuntimeError("boom")), CPU)


class TestBenchmarkQuantizer:

    def test_report_keys(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        result = mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)
        assert set(result) == set(FULL_RESULT)

    def test_the_q10_metrics_are_reported(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        result = mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)
        assert result["relative_l2_percentage"] == pytest.approx(
            result["relative_l2"] * 100
        )
        assert result["rmse"] == pytest.approx(math.sqrt(result["mse"]))
        assert 0.9 < result["cosine_similarity"] <= 1.0
        assert result["bits_per_weight"] > 0
        assert result["metadata_overhead"] >= 0

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.FP32,
            PrecisionType.FP16,
            PrecisionType.INT8,
            PrecisionType.INT4,
            PrecisionType.UINT4,
            PrecisionType.NF4,
            PrecisionType.FP4_E2M1,
        ],
        ids=lambda p: p.value,
    )
    def test_every_format_produces_a_complete_report(self, fast, weights, precision):
        quantizer = QuantizerRegistry.get(precision)
        result = mod.benchmark_quantizer(precision, quantizer, weights)
        assert result["name"] == precision.value
        assert result["implementation"] == quantizer.implementation
        assert result["quantization_ms"] > 0
        assert result["dequantization_ms"] > 0
        assert result["memory_bytes"] > 0
        assert result["mae"] >= 0
        assert result["rmse"] >= 0
        assert result["relative_l2"] >= 0

    def test_memory_figures_come_from_the_quantized_tensor(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.NF4)
        result = mod.benchmark_quantizer(PrecisionType.NF4, quantizer, weights)
        quantized = quantizer.quantize(weights)
        assert result["data_memory"] == quantized.data_memory_bytes
        assert result["metadata_memory"] == quantized.metadata_memory_bytes
        assert result["memory_bytes"] == quantized.total_memory_bytes

    def test_rmse_is_the_root_of_the_mean_square(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        result = mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)
        assert result["rmse"] == pytest.approx(math.sqrt(result["mse"]))

    def test_a_lossless_format_reports_no_error(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.FP32)
        result = mod.benchmark_quantizer(PrecisionType.FP32, quantizer, weights)
        assert result["mae"] == 0.0
        assert result["relative_l2"] == 0.0

    def test_compression_matches_the_byte_counts(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        result = mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)
        assert result["compression"] == pytest.approx(
            result["original_memory"] / result["memory_bytes"]
        )

    def test_a_shape_changing_quantizer_is_caught(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        with patch.object(quantizer, "dequantize", return_value=torch.ones(3)):
            with pytest.raises(AssertionError, match="Shape mismatch"):
                mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)

    def test_a_dtype_changing_quantizer_is_caught(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        wrong = torch.ones_like(weights, dtype=torch.float64)
        with patch.object(quantizer, "dequantize", return_value=wrong):
            with pytest.raises(AssertionError, match="Dtype mismatch"):
                mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)

    def test_a_non_finite_reconstruction_is_caught(self, fast, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        broken = torch.full_like(weights, float("nan"))
        with patch.object(quantizer, "dequantize", return_value=broken):
            with pytest.raises(ValueError, match="NaN or Inf"):
                mod.benchmark_quantizer(PrecisionType.INT8, quantizer, weights)

    def test_a_zero_tensor_does_not_divide_by_zero(self, fast):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        result = mod.benchmark_quantizer(
            PrecisionType.INT8, quantizer, torch.zeros(8, 8)
        )
        assert result["relative_l2"] == 0.0


class TestPrintResults:

    def test_no_results_says_so(self, capsys):
        mod.print_results([])
        assert "No successful quantizers" in capsys.readouterr().out

    def test_a_result_row_and_every_section(self, capsys):
        mod.print_results([FULL_RESULT])
        out = capsys.readouterr().out
        assert "int8" in out
        assert "native" in out
        assert "bits/w" in out
        assert "meta %" in out
        assert "Cosine" in out
        assert "Numerical Accuracy" in out
        assert "Summary" in out
        assert "Actual Memory Consumption" in out

    def test_the_summary_picks_the_best_of_each(self, capsys):
        accurate = dict(FULL_RESULT, name="fp16", relative_l2=0.0001)
        compact = dict(FULL_RESULT, name="int4", compression=8.0, memory_bytes=512)
        quick = dict(FULL_RESULT, name="fp32", quantization_ms=0.001)
        mod.print_results([accurate, compact, quick])
        out = capsys.readouterr().out
        assert "Best reconstruction accuracy: fp16" in out
        assert "Best compression: int4" in out
        assert "Fastest quantization: fp32" in out

    def test_actual_memory_names_the_smallest_format(self, capsys):
        compact = dict(FULL_RESULT, name="int4", memory_bytes=512, data_memory=512)
        mod.print_results([FULL_RESULT, compact])
        out = capsys.readouterr().out
        assert "Smallest format:      int4" in out
        assert "Source tensor:" in out
        assert "Sum across benchmarked formats" in out

    def test_returns_none(self):
        assert mod.print_results([FULL_RESULT]) is None


class TestRunBenchmark:

    def test_a_supported_run_passes_everything(self, fast, capsys):
        outcome = mod.run_benchmark(CPU, torch.randn(8, 8))
        assert len(outcome["results"]) == len(mod.PRECISIONS)
        assert outcome["skipped"] == []
        assert outcome["failures"] == []
        assert "Total tests: 16" in capsys.readouterr().out

    def test_an_unsupported_format_is_skipped_not_failed(self, fast, capsys):
        with patch.object(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            side_effect=lambda p, d: (
                "no backend support" if p is PrecisionType.FP64 else None
            ),
        ):
            outcome = mod.run_benchmark(CPU, torch.randn(8, 8))

        assert [s["name"] for s in outcome["skipped"]] == ["fp64"]
        assert outcome["skipped"][0]["reason"] == "no backend support"
        assert outcome["failures"] == []
        out = capsys.readouterr().out
        assert "SKIPPED: fp64: no backend support" in out

    def test_a_skipped_format_is_never_executed(self, fast):
        with patch.object(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            return_value="unsupported everywhere",
        ):
            with patch.object(mod, "benchmark_quantizer") as mock_run:
                outcome = mod.run_benchmark(CPU, torch.randn(8, 8))
        mock_run.assert_not_called()
        assert len(outcome["skipped"]) == len(mod.PRECISIONS)

    def test_an_implementation_error_stays_a_failure(self, fast, capsys):
        with patch.object(
            mod, "benchmark_quantizer", side_effect=RuntimeError("bug in quantizer")
        ):
            outcome = mod.run_benchmark(CPU, torch.randn(8, 8))

        assert len(outcome["failures"]) == len(mod.PRECISIONS)
        assert outcome["skipped"] == []
        assert "bug in quantizer" in outcome["failures"][0]["error"]
        assert "FAILED" in capsys.readouterr().out

    def test_one_failure_does_not_stop_the_rest(self, fast):
        real = mod.benchmark_quantizer

        def fail_on_int8(precision, quantizer, weights):
            if precision is PrecisionType.INT8:
                raise RuntimeError("only int8 is broken")
            return real(precision, quantizer, weights)

        with patch.object(mod, "benchmark_quantizer", side_effect=fail_on_int8):
            outcome = mod.run_benchmark(CPU, torch.randn(8, 8))

        assert [f["name"] for f in outcome["failures"]] == ["int8"]
        assert len(outcome["results"]) == len(mod.PRECISIONS) - 1

    def test_the_header_describes_the_tensor(self, fast, capsys):
        mod.run_benchmark(CPU, torch.randn(8, 8))
        out = capsys.readouterr().out
        assert "Device: cpu" in out
        assert "Parameters: 64" in out
        assert "Original memory:" in out


class TestMain:

    def test_runs_every_dtype_and_device_and_counts_them(self, monkeypatch, capsys):
        monkeypatch.setattr(mod, "WARMUP", 1)
        monkeypatch.setattr(mod, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "PRECISIONS", [PrecisionType.INT8, PrecisionType.NF4])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)
        monkeypatch.setattr(torch, "randn", lambda *a, **k: torch.ones(8, 8, **k))

        mod.main()

        out = capsys.readouterr().out
        assert "BENCHMARK COMPLETED" in out
        # 2 precisions x 3 source dtypes x 1 device
        assert "Total tests: 6" in out
        assert "Successful:  6" in out
        assert "Skipped:     0" in out
        assert "Failed:      0" in out

    def test_a_failure_sets_a_nonzero_exit_status(self, monkeypatch):
        monkeypatch.setattr(mod, "WARMUP", 1)
        monkeypatch.setattr(mod, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "PRECISIONS", [PrecisionType.INT8])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)
        monkeypatch.setattr(
            mod, "benchmark_quantizer", MagicMock(side_effect=RuntimeError("broken"))
        )

        with pytest.raises(SystemExit) as exit_info:
            mod.main()

        assert exit_info.value.code == 1

    def test_a_skip_alone_does_not_fail_the_run(self, monkeypatch, capsys):
        monkeypatch.setattr(mod, "WARMUP", 1)
        monkeypatch.setattr(mod, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "PRECISIONS", [PrecisionType.INT8])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)
        monkeypatch.setattr(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda p, d: "nope",
        )

        mod.main()

        out = capsys.readouterr().out
        assert "Skipped:     3" in out
        assert "Failed:      0" in out

    def test_only_cpu_is_used_when_no_accelerator_is_detected(
        self, monkeypatch, capsys
    ):
        monkeypatch.setattr(mod, "WARMUP", 1)
        monkeypatch.setattr(mod, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "PRECISIONS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "SOURCE_DTYPES", [torch.float32])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)

        mod.main()

        out = capsys.readouterr().out
        assert "Total tests: 1" in out
        assert "Device: cpu" in out

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="needs a second device to benchmark",
    )
    def test_a_detected_accelerator_is_benchmarked_too(self, monkeypatch, capsys):
        monkeypatch.setattr(mod, "WARMUP", 1)
        monkeypatch.setattr(mod, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "PRECISIONS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "SOURCE_DTYPES", [torch.float32])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: MPS)

        mod.main()

        out = capsys.readouterr().out
        # One precision, one source dtype, across cpu and the accelerator.
        assert "Total tests: 2" in out
        assert "Device: cpu" in out
        assert "Device: mps" in out
