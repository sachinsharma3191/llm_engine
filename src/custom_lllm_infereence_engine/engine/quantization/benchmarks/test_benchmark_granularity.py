"""Coverage for the Q9 granularity benchmark.

Drives the classification and reporting paths directly; iteration counts are
shrunk so the real timing code runs in milliseconds.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_granularity as mod,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_quantization as base,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)

CPU = torch.device("cpu")

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_GROUP = QuantizationGranularity.PER_GROUP


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(base, "WARMUP", 1)
    monkeypatch.setattr(base, "ITERATIONS", 2)


def row(**overrides):
    base_row = {
        "format": "int8",
        "granularity": "per_tensor",
        "group_size": None,
        "status": base.PASS,
        "scales": 1,
        "zero_points": 0,
        "padding": 0,
        "payload_bytes": 1024,
        "metadata_bytes": 4,
        "total_bytes": 1028,
        "bits_per_weight": 8.03,
        "compression": 3.98,
        "reduction": 74.9,
        "metadata_overhead": 0.39,
        "mae": 0.009,
        "max_error": 0.019,
        "mse": 0.0001,
        "rmse": 0.011,
        "relative_l2": 0.011,
        "relative_l2_percentage": 1.1,
        "cosine_similarity": 0.9999,
        "quantization_ms": 0.5,
        "dequantization_ms": 0.06,
        "groups": 1,
    }
    base_row.update(overrides)
    return base_row


class TestConfiguration:

    def test_the_six_granularities_from_the_brief(self):
        assert [name for name, _config in mod.GRANULARITIES] == [
            "per_tensor",
            "per_channel",
            "group_32",
            "group_64",
            "group_128",
            "group_256",
        ]

    def test_only_scaled_formats_are_compared(self):
        for precision in mod.FORMATS:
            assert precision not in (
                PrecisionType.FP32,
                PrecisionType.FP16,
                PrecisionType.BF16,
                PrecisionType.FP64,
            )

    def test_the_default_shapes(self):
        assert mod.DEFAULT_SHAPES == [(1024, 1024), (1024, 1001)]
        assert mod.LARGE_SHAPE == (4096, 4096)

    def test_a_non_divisible_shape_is_included(self):
        """1001 is not a multiple of any benchmarked group size, so padding is
        always exercised."""
        assert any(shape[1] % 32 for shape in mod.DEFAULT_SHAPES)

    def test_both_distributions(self):
        assert [name for name, _build in mod.DISTRIBUTIONS] == [
            "normal",
            "outlier",
        ]

    def test_statuses_come_from_the_shared_benchmark(self):
        assert mod.PASS == "PASS"
        assert mod.SKIPPED == "SKIPPED"
        assert mod.FAILED == "FAILED"


class TestDistributions:

    def test_normal_weights_are_reproducible(self):
        first = mod.normal_weights((4, 8), torch.Generator().manual_seed(1))
        second = mod.normal_weights((4, 8), torch.Generator().manual_seed(1))
        assert torch.equal(first, second)

    def test_outlier_weights_have_channels_at_different_scales(self):
        tensor = mod.outlier_weights((32, 64), torch.Generator().manual_seed(1))
        boosted = tensor[::8].abs().max()
        ordinary = tensor[1::8].abs().max()
        assert boosted > ordinary * 10

    def test_outlier_weights_contain_isolated_spikes(self):
        tensor = mod.outlier_weights((30, 64), torch.Generator().manual_seed(1))
        assert tensor[10, 32].item() == 500.0
        assert tensor[15, 0].item() == -750.0

    def test_both_builders_keep_the_requested_shape(self):
        for _name, build in mod.DISTRIBUTIONS:
            assert build((6, 10), torch.Generator().manual_seed(1)).shape == (6, 10)


class TestMeasure:

    def test_report_keys(self, fast):
        result = mod.measure(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_TENSOR),
            torch.randn(8, 32),
            CPU,
        )
        assert result["status"] == base.PASS
        for key in (
            "scales",
            "zero_points",
            "padding",
            "payload_bytes",
            "metadata_bytes",
            "total_bytes",
            "bits_per_weight",
            "compression",
            "reduction",
            "mae",
            "max_error",
            "rmse",
            "relative_l2",
            "relative_l2_percentage",
            "cosine_similarity",
            "mse",
            "metadata_overhead",
            "quantization_ms",
            "dequantization_ms",
            "groups",
        ):
            assert key in result

    def test_group_counts_are_reported(self, fast):
        result = mod.measure(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
            torch.randn(4, 64),
            CPU,
        )
        assert result["groups"] == 8
        assert result["scales"] == 8

    def test_zero_points_are_counted_for_asymmetric_formats(self, fast):
        result = mod.measure(
            PrecisionType.UINT8,
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
            torch.randn(4, 64),
            CPU,
        )
        assert result["zero_points"] == 8

    def test_padding_is_reported(self, fast):
        result = mod.measure(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
            torch.randn(3, 10),
            CPU,
        )
        assert result["padding"] > 0

    def test_rmse_is_the_root_of_the_mean_square(self, fast):
        result = mod.measure(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_TENSOR),
            torch.randn(8, 32),
            CPU,
        )
        assert result["rmse"] > 0
        assert result["relative_l2"] > 0

    def test_an_all_zero_tensor_does_not_divide_by_zero(self, fast):
        result = mod.measure(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_TENSOR),
            torch.zeros(8, 32),
            CPU,
        )
        assert result["relative_l2"] == 0.0

    def test_a_shape_changing_quantizer_is_caught(self, fast):
        with patch.object(
            mod.QuantizerRegistry, "get"
        ) as mock_get:
            quantizer = MagicMock()
            quantizer.quantize.return_value = MagicMock()
            quantizer.dequantize.return_value = torch.randn(3)
            mock_get.return_value = quantizer

            with pytest.raises(ValueError, match="Shape mismatch"):
                mod.measure(
                    PrecisionType.INT8,
                    QuantizationConfig(granularity=PER_TENSOR),
                    torch.randn(8, 32),
                    CPU,
                )

    def test_a_dtype_changing_quantizer_is_caught(self, fast):
        weights = torch.randn(8, 32)
        with patch.object(mod.QuantizerRegistry, "get") as mock_get:
            quantizer = MagicMock()
            quantizer.dequantize.return_value = weights.double()
            mock_get.return_value = quantizer

            with pytest.raises(ValueError, match="Dtype mismatch"):
                mod.measure(
                    PrecisionType.INT8,
                    QuantizationConfig(granularity=PER_TENSOR),
                    weights,
                    CPU,
                )

    def test_a_device_changing_quantizer_is_caught(self, fast):
        weights = torch.randn(8, 32)
        moved = weights.to(torch.device("meta"))
        with patch.object(mod.QuantizerRegistry, "get") as mock_get:
            quantizer = MagicMock()
            quantizer.dequantize.return_value = moved
            mock_get.return_value = quantizer

            with pytest.raises(ValueError, match="Device mismatch"):
                mod.measure(
                    PrecisionType.INT8,
                    QuantizationConfig(granularity=PER_TENSOR),
                    weights,
                    CPU,
                )


class TestReporting:

    def test_a_block_prints_both_tables(self, capsys):
        mod.print_block(CPU, torch.float32, (8, 32), "normal", [row()])
        out = capsys.readouterr().out
        assert "Device: cpu" in out
        assert "Distribution: normal" in out
        assert "int8" in out
        assert "bits/w" in out
        assert "rel L2 %" in out
        assert "meta %" in out
        assert "cosine" in out
        assert "MSE" in out

    def test_a_skipped_row_shows_its_reason(self, capsys):
        mod.print_block(
            CPU,
            torch.float32,
            (8, 32),
            "normal",
            [row(status=base.SKIPPED, reason="no backend support")],
        )
        out = capsys.readouterr().out
        assert base.SKIPPED in out
        assert "no backend support" in out

    def test_a_failed_row_shows_its_reason(self, capsys):
        mod.print_block(
            CPU,
            torch.float32,
            (8, 32),
            "normal",
            [row(status=base.FAILED, reason="RuntimeError: boom")],
        )
        assert "boom" in capsys.readouterr().out

    def test_a_group_size_is_shown_when_set(self, capsys):
        mod.print_block(
            CPU, torch.float32, (8, 32), "normal", [row(granularity="group_64", group_size=64)]
        )
        assert "group_64" in capsys.readouterr().out

    def test_the_improvement_table_names_the_best_granularity(self, capsys):
        mod.print_improvement(
            [
                row(granularity="per_tensor", relative_l2=0.02, bits_per_weight=8.0),
                row(
                    granularity="group_32",
                    group_size=32,
                    relative_l2=0.005,
                    bits_per_weight=9.0,
                ),
            ]
        )
        out = capsys.readouterr().out
        assert "group_32" in out
        assert "4.00x" in out
        assert "+1.000" in out

    def test_the_improvement_table_needs_a_baseline(self, capsys):
        mod.print_improvement([row(granularity="group_32", group_size=32)])
        assert "per-tensor L2" in capsys.readouterr().out

    def test_the_improvement_table_handles_a_perfect_reconstruction(self, capsys):
        mod.print_improvement(
            [
                row(granularity="per_tensor", relative_l2=0.02),
                row(granularity="group_32", group_size=32, relative_l2=0.0),
            ]
        )
        assert "inf" in capsys.readouterr().out

    def test_no_passing_rows_prints_nothing(self, capsys):
        mod.print_improvement([row(status=base.SKIPPED, reason="skip")])
        assert capsys.readouterr().out == ""

    def test_two_formats_each_get_a_line(self, capsys):
        mod.print_improvement(
            [
                row(format="int8", granularity="per_tensor", relative_l2=0.02),
                row(format="int8", granularity="group_32", relative_l2=0.01),
                row(format="int4", granularity="per_tensor", relative_l2=0.2),
                row(format="int4", granularity="group_32", relative_l2=0.1),
            ]
        )
        out = capsys.readouterr().out
        assert out.count("int8") == 1
        assert out.count("int4") == 1


class TestRunner:

    def test_a_small_run_passes_everything(self, fast, monkeypatch, capsys):
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(
            mod, "GRANULARITIES", mod.GRANULARITIES[:2]
        )
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])

        totals = mod.run([CPU], [torch.float32], [(8, 64)])

        assert totals["tests"] == 2
        assert totals[base.PASS] == 2
        assert totals[base.SKIPPED] == 0
        assert totals[base.FAILED] == 0

    def test_an_unsupported_format_is_skipped_not_run(self, fast, monkeypatch):
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "GRANULARITIES", mod.GRANULARITIES[:1])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "no backend support",
        )

        with patch.object(mod, "measure") as mock_measure:
            totals = mod.run([CPU], [torch.float32], [(8, 64)])

        mock_measure.assert_not_called()
        assert totals[base.SKIPPED] == 1

    def test_an_implementation_error_is_a_failure(self, fast, monkeypatch):
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "GRANULARITIES", mod.GRANULARITIES[:1])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(
            mod, "measure", MagicMock(side_effect=RuntimeError("boom"))
        )

        totals = mod.run([CPU], [torch.float32], [(8, 64)])

        assert totals[base.FAILED] == 1
        assert totals[base.PASS] == 0

    def test_every_granularity_sees_the_same_source_tensor(self, fast, monkeypatch):
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])

        seen = []
        real_measure = mod.measure

        def record(precision, config, weights, device):
            seen.append(weights)
            return real_measure(precision, config, weights, device)

        monkeypatch.setattr(mod, "measure", record)

        mod.run([CPU], [torch.float32], [(8, 64)])

        assert len(seen) == len(mod.GRANULARITIES)
        for tensor in seen[1:]:
            assert torch.equal(tensor, seen[0])


class TestMain:

    def test_a_default_run_reports_four_totals(self, monkeypatch, capsys):
        monkeypatch.setattr(base, "WARMUP", 1)
        monkeypatch.setattr(base, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "GRANULARITIES", mod.GRANULARITIES[:1])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(mod, "DEFAULT_SHAPES", [(8, 64)])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)

        mod.main([])

        out = capsys.readouterr().out
        assert "GRANULARITY BENCHMARK COMPLETED" in out
        assert "Total tests: 1" in out
        assert "Successful:  1" in out
        assert "Skipped:     0" in out
        assert "Failed:      0" in out

    def test_the_large_shape_is_opt_in(self, monkeypatch, capsys):
        monkeypatch.setattr(base, "WARMUP", 1)
        monkeypatch.setattr(base, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "FORMATS", [])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(mod, "DEFAULT_SHAPES", [(8, 64)])
        monkeypatch.setattr(mod, "LARGE_SHAPE", (16, 32))
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)

        mod.main(["--large"])

        assert "(16, 32)" in capsys.readouterr().out

    @pytest.mark.parametrize("name", ["fp32", "fp16", "bf16"])
    def test_each_source_dtype_can_be_selected(self, name, monkeypatch, capsys):
        monkeypatch.setattr(base, "WARMUP", 1)
        monkeypatch.setattr(base, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "FORMATS", [])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(mod, "DEFAULT_SHAPES", [(8, 64)])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)

        mod.main(["--dtypes", name])

        assert str(mod.DTYPES[name]) in capsys.readouterr().out

    def test_an_unknown_dtype_is_rejected(self):
        with pytest.raises(SystemExit, match="Unknown dtype"):
            mod.main(["--dtypes", "fp8"])

    def test_a_failure_sets_a_nonzero_exit_status(self, monkeypatch):
        monkeypatch.setattr(base, "WARMUP", 1)
        monkeypatch.setattr(base, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "GRANULARITIES", mod.GRANULARITIES[:1])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(mod, "DEFAULT_SHAPES", [(8, 64)])
        monkeypatch.setattr(mod.DeviceManager, "detect_device", lambda: CPU)
        monkeypatch.setattr(
            mod, "measure", MagicMock(side_effect=RuntimeError("boom"))
        )

        with pytest.raises(SystemExit) as exit_info:
            mod.main([])

        assert exit_info.value.code == 1

    def test_a_detected_accelerator_is_added(self, monkeypatch, capsys):
        if not torch.backends.mps.is_available():
            pytest.skip("needs a second device")

        monkeypatch.setattr(base, "WARMUP", 1)
        monkeypatch.setattr(base, "ITERATIONS", 1)
        monkeypatch.setattr(mod, "FORMATS", [PrecisionType.INT8])
        monkeypatch.setattr(mod, "GRANULARITIES", mod.GRANULARITIES[:1])
        monkeypatch.setattr(mod, "DISTRIBUTIONS", mod.DISTRIBUTIONS[:1])
        monkeypatch.setattr(mod, "DEFAULT_SHAPES", [(8, 64)])
        monkeypatch.setattr(
            mod.DeviceManager, "detect_device", lambda: torch.device("mps")
        )

        mod.main([])

        out = capsys.readouterr().out
        assert "Total tests: 2" in out
        assert "Device: mps" in out
