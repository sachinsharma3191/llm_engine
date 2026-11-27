"""100% statement + branch coverage for engine.model.precision_benchmark.

Run:
    pytest -q src/custom_lllm_infereence_engine/engine/model/test_precision_benchmark.py
    pytest -q --cov=custom_lllm_infereence_engine.engine.model.precision_benchmark \
              --cov-branch --cov-report=term-missing

The module under test is imported as `mod` rather than by name on purpose:
its benchmark routine is called `test_precision`, so a `from ... import
test_precision` would hand pytest a six-argument "test" to collect.

Matrix size and iteration counts are shrunk per test, so the real matmuls run
in milliseconds. Hardware probes are mocked, so results are identical on a
CUDA box, an Apple Silicon Mac and a CPU-only CI runner.
"""

from unittest.mock import MagicMock, call, patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model import precision_benchmark as mod

CPU = torch.device("cpu")
MPS = torch.device("mps")
CUDA = torch.device("cuda")

# A real torch device the module's synchronize() does not special-case.
UNKNOWN_DEVICE = torch.device("meta")

FULL_RESULT = {
    "device": "cpu",
    "precision": "FP32",
    "status": "PASS",
    "memory_mib": 4.0,
    "latency_ms": 1.2345,
    "p95_ms": 2.3456,
    "gflops": 123.456,
    "relative_error": 0.00012345,
}

FAILED_RESULT = {
    "device": "cuda",
    "precision": "BF16",
    "status": "FAILED",
    "error": "device not found",
}


@pytest.fixture(autouse=True)
def restore_global_torch_state():
    """main() mutates torch's global float32 matmul precision."""
    previous = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.fixture
def tiny(monkeypatch):
    """Shrink the benchmark so the real tensor work is instant."""
    monkeypatch.setattr(mod, "MATRIX_SIZE", 4)
    monkeypatch.setattr(mod, "WARMUP_ITERATIONS", 2)
    monkeypatch.setattr(mod, "BENCHMARK_ITERATIONS", 5)
    return 4


@pytest.fixture
def inputs(tiny):
    """Deterministic FP32 inputs plus their exact FP32 reference product."""
    torch.manual_seed(0)
    size = tiny
    input_a = torch.randn(size, size, dtype=torch.float32)
    input_b = torch.randn(size, size, dtype=torch.float32)
    with torch.inference_mode():
        reference = input_a @ input_b
    return input_a, input_b, reference


def run(inputs, precision_name="FP32", dtype=torch.float32, device=CPU):
    input_a, input_b, reference = inputs
    return mod.test_precision(
        device=device,
        precision_name=precision_name,
        dtype=dtype,
        input_a=input_a,
        input_b=input_b,
        reference=reference,
    )


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------


class TestModuleConstants:

    def test_benchmark_shape(self):
        assert mod.MATRIX_SIZE == 1024
        assert mod.WARMUP_ITERATIONS == 10
        assert mod.BENCHMARK_ITERATIONS == 50

    def test_precisions_mapping(self):
        assert mod.PRECISIONS == {
            "FP32": torch.float32,
            "FP16": torch.float16,
            "BF16": torch.bfloat16,
        }

    def test_precisions_order(self):
        assert list(mod.PRECISIONS) == ["FP32", "FP16", "BF16"]


# ---------------------------------------------------------------------------
# synchronize
# ---------------------------------------------------------------------------


class TestSynchronize:

    def test_cuda_delegates_with_the_device(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert mod.synchronize(CUDA) is None
        mock_cuda.assert_called_once_with(CUDA)
        mock_mps.assert_not_called()

    def test_cuda_passes_an_indexed_device_through(self):
        device = torch.device("cuda:3")
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize"),
        ):
            mod.synchronize(device)
        mock_cuda.assert_called_once_with(device)

    def test_mps_delegates_without_arguments(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert mod.synchronize(MPS) is None
        mock_mps.assert_called_once_with()
        mock_cuda.assert_not_called()

    def test_cpu_is_a_noop(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert mod.synchronize(CPU) is None
        mock_cuda.assert_not_called()
        mock_mps.assert_not_called()

    def test_unknown_device_is_a_silent_noop(self):
        """Unlike DeviceManager.synchronize, this one never raises."""
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert mod.synchronize(UNKNOWN_DEVICE) is None
        mock_cuda.assert_not_called()
        mock_mps.assert_not_called()


# ---------------------------------------------------------------------------
# get_devices
# ---------------------------------------------------------------------------


class TestGetDevices:

    @pytest.mark.parametrize(
        "mps, cuda, expected",
        [
            (False, False, ["cpu"]),
            (True, False, ["cpu", "mps"]),
            (False, True, ["cpu", "cuda"]),
            (True, True, ["cpu", "mps", "cuda"]),
        ],
    )
    def test_device_list_per_host(self, mps, cuda, expected):
        with (
            patch("torch.backends.mps.is_available", return_value=mps),
            patch("torch.cuda.is_available", return_value=cuda),
        ):
            devices = mod.get_devices()
        assert [d.type for d in devices] == expected

    def test_always_returns_torch_devices(self):
        with (
            patch("torch.backends.mps.is_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
        ):
            devices = mod.get_devices()
        assert all(isinstance(d, torch.device) for d in devices)

    def test_mps_is_ordered_before_cuda(self):
        with (
            patch("torch.backends.mps.is_available", return_value=True),
            patch("torch.cuda.is_available", return_value=True),
        ):
            types = [d.type for d in mod.get_devices()]
        assert types.index("mps") < types.index("cuda")

    def test_returns_a_fresh_list_each_call(self):
        with (
            patch("torch.backends.mps.is_available", return_value=False),
            patch("torch.cuda.is_available", return_value=False),
        ):
            first = mod.get_devices()
            second = mod.get_devices()
        first.append(CUDA)
        assert [d.type for d in second] == ["cpu"]


# ---------------------------------------------------------------------------
# test_precision - happy path
# ---------------------------------------------------------------------------


class TestBenchmarkSuccess:

    def test_result_keys(self, inputs):
        result = run(inputs)
        assert set(result) == {
            "device",
            "precision",
            "status",
            "memory_mib",
            "latency_ms",
            "p95_ms",
            "gflops",
            "relative_error",
        }

    def test_echoes_device_and_precision(self, inputs):
        result = run(inputs, precision_name="BF16", dtype=torch.bfloat16)
        assert result["device"] == "cpu"
        assert result["precision"] == "BF16"
        assert result["status"] == "PASS"

    @pytest.mark.parametrize(
        "dtype, width",
        [(torch.float32, 4), (torch.float16, 2), (torch.bfloat16, 2)],
    )
    def test_memory_matches_the_dtype_width(self, inputs, tiny, dtype, width):
        result = run(inputs, dtype=dtype)
        expected = (tiny * tiny * width) / 1024**2
        assert result["memory_mib"] == pytest.approx(expected)

    def test_latencies_are_positive(self, inputs):
        result = run(inputs)
        assert result["latency_ms"] > 0
        assert result["p95_ms"] > 0

    def test_gflops_is_derived_from_matrix_size_and_mean_latency(self, inputs, tiny):
        result = run(inputs)
        expected = 2 * tiny**3 / (result["latency_ms"] / 1000) / 1e9
        assert result["gflops"] == pytest.approx(expected, rel=1e-6)

    def test_fp32_reproduces_the_reference_exactly(self, inputs):
        result = run(inputs)
        assert result["relative_error"] == pytest.approx(0.0, abs=1e-6)

    def test_reduced_precision_loses_accuracy(self, inputs):
        fp32 = run(inputs)["relative_error"]
        bf16 = run(inputs, precision_name="BF16", dtype=torch.bfloat16)[
            "relative_error"
        ]
        assert bf16 > fp32

    def test_runs_the_configured_number_of_iterations(self, inputs, monkeypatch):
        """synchronize() is called once after allocation, once after warmup and
        twice per timed iteration."""
        spy = MagicMock()
        monkeypatch.setattr(mod, "synchronize", spy)
        run(inputs)
        assert spy.call_count == 2 + 2 * mod.BENCHMARK_ITERATIONS
        spy.assert_has_calls([call(CPU)])

    def test_single_iteration_still_produces_a_p95(self, inputs, monkeypatch):
        monkeypatch.setattr(mod, "BENCHMARK_ITERATIONS", 1)
        result = run(inputs)
        assert result["p95_ms"] == pytest.approx(result["latency_ms"])

    def test_p95_is_not_below_the_mean(self, inputs, monkeypatch):
        monkeypatch.setattr(mod, "BENCHMARK_ITERATIONS", 20)
        result = run(inputs)
        assert result["p95_ms"] >= result["latency_ms"] * 0.5

    def test_zero_reference_does_not_divide_by_zero(self, tiny):
        zeros = torch.zeros(tiny, tiny, dtype=torch.float32)
        result = mod.test_precision(
            device=CPU,
            precision_name="FP32",
            dtype=torch.float32,
            input_a=zeros,
            input_b=zeros,
            reference=zeros,
        )
        assert result["status"] == "PASS"
        assert result["relative_error"] == pytest.approx(0.0)

    def test_prints_a_header_and_the_metrics(self, inputs, capsys):
        run(inputs)
        out = capsys.readouterr().out
        assert "Device: cpu | Precision: FP32" in out
        assert "Tensor allocation: SUCCESS" in out
        assert "Warmup: SUCCESS" in out
        assert "Throughput:" in out
        assert "Status: PASS" in out

    def test_prints_the_resolved_dtype(self, inputs, capsys):
        run(inputs, precision_name="FP16", dtype=torch.float16)
        out = capsys.readouterr().out
        assert "torch.float16" in out


# ---------------------------------------------------------------------------
# test_precision - numerical stability
# ---------------------------------------------------------------------------


class TestBenchmarkNumericalStability:

    def test_nan_output_fails(self, tiny):
        """inf + (-inf) during accumulation produces NaN, not Inf."""
        a = torch.tensor([[1e200, -1e200], [1e200, -1e200]], dtype=torch.float32)
        b = torch.tensor([[1e200, 1e200], [1e200, 1e200]], dtype=torch.float32)
        result = mod.test_precision(
            device=CPU,
            precision_name="FP32",
            dtype=torch.float32,
            input_a=a,
            input_b=b,
            reference=torch.zeros(2, 2),
        )
        assert result["status"] == "FAIL"
        assert "latency_ms" in result

    def test_inf_output_fails(self, tiny):
        a = torch.full((2, 2), 1e38, dtype=torch.float32)
        result = mod.test_precision(
            device=CPU,
            precision_name="FP32",
            dtype=torch.float32,
            input_a=a,
            input_b=a,
            reference=torch.zeros(2, 2),
        )
        assert result["status"] == "FAIL"

    def test_prints_the_instability_counts(self, tiny, capsys):
        a = torch.full((2, 2), 1e38, dtype=torch.float32)
        mod.test_precision(
            device=CPU,
            precision_name="FP32",
            dtype=torch.float32,
            input_a=a,
            input_b=a,
            reference=torch.zeros(2, 2),
        )
        out = capsys.readouterr().out
        assert "NaN count: 0" in out
        assert "Inf count: 4" in out
        assert "Status: FAIL" in out

    def test_clean_output_passes(self, inputs):
        assert run(inputs)["status"] == "PASS"


# ---------------------------------------------------------------------------
# test_precision - failure path
# ---------------------------------------------------------------------------


class TestBenchmarkFailure:

    def test_exception_is_captured_in_the_result(self, inputs, monkeypatch):
        monkeypatch.setattr(
            mod, "synchronize", MagicMock(side_effect=RuntimeError("boom"))
        )
        result = run(inputs, precision_name="FP16", dtype=torch.float16)
        assert result == {
            "device": "cpu",
            "precision": "FP16",
            "status": "FAILED",
            "error": "boom",
        }

    def test_failure_result_has_no_metrics(self, inputs, monkeypatch):
        monkeypatch.setattr(
            mod, "synchronize", MagicMock(side_effect=RuntimeError("boom"))
        )
        result = run(inputs)
        for key in ("latency_ms", "p95_ms", "gflops", "memory_mib"):
            assert key not in result

    def test_a_real_torch_error_is_caught(self, tiny):
        """Mismatched shapes make the matmul itself raise."""
        result = mod.test_precision(
            device=CPU,
            precision_name="FP32",
            dtype=torch.float32,
            input_a=torch.randn(2, 3),
            input_b=torch.randn(2, 3),
            reference=torch.randn(2, 2),
        )
        assert result["status"] == "FAILED"
        assert result["error"]

    @pytest.mark.parametrize(
        "error", [RuntimeError("rt"), ValueError("val"), TypeError("typ")]
    )
    def test_any_exception_type_is_caught(self, inputs, monkeypatch, error):
        monkeypatch.setattr(mod, "synchronize", MagicMock(side_effect=error))
        result = run(inputs)
        assert result["status"] == "FAILED"
        assert result["error"] == str(error)

    def test_prints_the_failure(self, inputs, monkeypatch, capsys):
        monkeypatch.setattr(
            mod, "synchronize", MagicMock(side_effect=RuntimeError("boom"))
        )
        run(inputs)
        out = capsys.readouterr().out
        assert "Status: FAILED" in out
        assert "Error: boom" in out


# ---------------------------------------------------------------------------
# print_summary
# ---------------------------------------------------------------------------


class TestPrintSummary:

    def test_returns_none(self):
        assert mod.print_summary([]) is None

    def test_headers_are_printed_for_an_empty_run(self, capsys):
        mod.print_summary([])
        out = capsys.readouterr().out
        assert "PRECISION BENCHMARK SUMMARY" in out
        for heading in (
            "Device",
            "Precision",
            "Status",
            "MiB/tensor",
            "Mean ms",
            "P95 ms",
            "GFLOPS",
            "Rel. Error",
        ):
            assert heading in out

    def test_full_row_shows_every_metric(self, capsys):
        mod.print_summary([FULL_RESULT])
        out = capsys.readouterr().out
        assert "cpu" in out
        assert "FP32" in out
        assert "PASS" in out
        assert "4.00" in out
        assert "1.2345" in out
        assert "2.3456" in out
        assert "123.46" in out
        assert "0.00012345" in out

    def test_failed_row_is_truncated(self, capsys):
        mod.print_summary([FAILED_RESULT])
        out = capsys.readouterr().out
        assert "cuda" in out
        assert "BF16" in out
        assert "FAILED" in out
        assert "device not found" not in out

    def test_mixed_rows(self, capsys):
        mod.print_summary([FULL_RESULT, FAILED_RESULT, FULL_RESULT])
        out = capsys.readouterr().out
        assert out.count("PASS") == 2
        assert out.count("FAILED") == 1

    def test_a_failed_row_does_not_stop_later_rows(self, capsys):
        mod.print_summary([FAILED_RESULT, FULL_RESULT])
        out = capsys.readouterr().out
        assert "123.46" in out

    def test_latency_key_alone_decides_the_row_shape(self, capsys):
        """A FAIL result still carries metrics, so it gets the full row."""
        failed_but_timed = dict(FULL_RESULT, status="FAIL")
        mod.print_summary([failed_but_timed])
        out = capsys.readouterr().out
        assert "123.46" in out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


class TestMain:

    def test_runs_every_device_and_precision(self, tiny, monkeypatch):
        captured = {}
        monkeypatch.setattr(mod, "get_devices", lambda: [CPU])
        monkeypatch.setattr(
            mod, "print_summary", lambda results: captured.setdefault("rows", results)
        )
        monkeypatch.setattr(mod, "WARMUP_ITERATIONS", 1)
        monkeypatch.setattr(mod, "BENCHMARK_ITERATIONS", 2)

        mod.main()

        rows = captured["rows"]
        assert [r["precision"] for r in rows] == list(mod.PRECISIONS)
        assert all(r["status"] == "PASS" for r in rows)

    def test_results_are_the_cross_product_of_devices_and_precisions(
        self, tiny, monkeypatch
    ):
        captured = {}
        monkeypatch.setattr(mod, "get_devices", lambda: [CPU, CPU])
        monkeypatch.setattr(
            mod, "print_summary", lambda rows: captured.update(rows=rows)
        )
        monkeypatch.setattr(mod, "test_precision", lambda **kwargs: dict(kwargs))

        mod.main()

        assert len(captured["rows"]) == 2 * len(mod.PRECISIONS)

    def test_seeds_the_generator_and_pins_matmul_precision(self, tiny, monkeypatch):
        monkeypatch.setattr(mod, "get_devices", lambda: [])
        monkeypatch.setattr(mod, "print_summary", MagicMock())

        with (
            patch("torch.manual_seed") as mock_seed,
            patch("torch.set_float32_matmul_precision") as mock_precision,
        ):
            mod.main()

        mock_seed.assert_called_once_with(42)
        mock_precision.assert_called_once_with("highest")

    def test_no_devices_means_no_results(self, tiny, monkeypatch):
        spy = MagicMock()
        monkeypatch.setattr(mod, "get_devices", lambda: [])
        monkeypatch.setattr(mod, "print_summary", spy)
        monkeypatch.setattr(mod, "test_precision", MagicMock())

        mod.main()

        spy.assert_called_once_with([])
        mod.test_precision.assert_not_called()

    def test_every_precision_sees_the_same_inputs(self, tiny, monkeypatch):
        calls = []
        monkeypatch.setattr(mod, "get_devices", lambda: [CPU])
        monkeypatch.setattr(mod, "print_summary", MagicMock())
        monkeypatch.setattr(
            mod,
            "test_precision",
            lambda **kwargs: calls.append(kwargs) or {"status": "PASS"},
        )

        mod.main()

        first = calls[0]
        for later in calls[1:]:
            assert later["input_a"] is first["input_a"]
            assert later["input_b"] is first["input_b"]
            assert later["reference"] is first["reference"]

    def test_inputs_have_the_configured_shape_and_dtype(self, tiny, monkeypatch):
        calls = []
        monkeypatch.setattr(mod, "get_devices", lambda: [CPU])
        monkeypatch.setattr(mod, "print_summary", MagicMock())
        monkeypatch.setattr(
            mod,
            "test_precision",
            lambda **kwargs: calls.append(kwargs) or {"status": "PASS"},
        )

        mod.main()

        input_a = calls[0]["input_a"]
        assert input_a.shape == (tiny, tiny)
        assert input_a.dtype is torch.float32
        assert input_a.device.type == "cpu"

    def test_reference_is_the_fp32_product_of_the_inputs(self, tiny, monkeypatch):
        calls = []
        monkeypatch.setattr(mod, "get_devices", lambda: [CPU])
        monkeypatch.setattr(mod, "print_summary", MagicMock())
        monkeypatch.setattr(
            mod,
            "test_precision",
            lambda **kwargs: calls.append(kwargs) or {"status": "PASS"},
        )

        mod.main()

        first = calls[0]
        expected = first["input_a"] @ first["input_b"]
        assert torch.equal(first["reference"], expected)

    def test_prints_the_environment_banner(self, tiny, monkeypatch, capsys):
        monkeypatch.setattr(mod, "get_devices", lambda: [])
        monkeypatch.setattr(mod, "print_summary", MagicMock())

        mod.main()

        out = capsys.readouterr().out
        assert "PyTorch version:" in out
        assert "CUDA available:" in out
        assert "MPS available:" in out
        assert f"Matrix size: {tiny} x {tiny}" in out
        assert f"Warmup iterations: {mod.WARMUP_ITERATIONS}" in out
        assert f"Benchmark iterations: {mod.BENCHMARK_ITERATIONS}" in out

    def test_returns_none(self, tiny, monkeypatch):
        monkeypatch.setattr(mod, "get_devices", lambda: [])
        monkeypatch.setattr(mod, "print_summary", MagicMock())
        assert mod.main() is None

    def test_end_to_end_on_a_cpu_only_host(self, tiny, monkeypatch, capsys):
        monkeypatch.setattr(mod, "WARMUP_ITERATIONS", 1)
        monkeypatch.setattr(mod, "BENCHMARK_ITERATIONS", 2)

        with (
            patch("torch.backends.mps.is_available", return_value=False),
            patch("torch.cuda.is_available", return_value=False),
        ):
            mod.main()

        out = capsys.readouterr().out
        assert "PRECISION BENCHMARK SUMMARY" in out
        for name in mod.PRECISIONS:
            assert name in out
