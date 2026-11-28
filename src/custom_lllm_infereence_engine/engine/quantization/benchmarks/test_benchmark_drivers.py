"""Integration coverage for the two Q10 benchmark drivers.

The model-weight driver is exercised against the synthetic causal LM from
test_model_weights, so nothing here downloads a model. The real-model run is
a separate command, kept out of the default suite.
"""

import json

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.loader import LoadedModel
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_model_weights as model_driver,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_fp8_backends as fp8_driver,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_outliers as outlier_driver,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.outlier_workloads import (
    OutlierSpec,
    build_workload,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.profiles import (
    get_profile,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.test_model_weights import (
    CausalLM,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    LatencyProfiler,
)

CPU = torch.device("cpu")


@pytest.fixture
def tiny_profile():
    """A profile small enough to run inside a unit test."""
    profile = get_profile("smoke")
    return type(profile)(
        **{
            **profile.__dict__,
            "precisions": (PrecisionType.INT8,),
            "granularities": profile.granularities[:2],
            "synthetic_shapes": ((16, 32),),
            "outlier_specs": (OutlierSpec(outlier_percentage=0.0),),
            "warmup_iterations": 0,
            "measured_iterations": 1,
        }
    )


# ---------------------------------------------------------------------------
# Q10.8 driver
# ---------------------------------------------------------------------------

class TestOutlierDriver:

    def test_a_small_run_passes_everything(self, tiny_profile):
        report = outlier_driver.run(tiny_profile, CPU, seed=1)

        assert report.totals["total"] == 2
        assert report.totals["successful"] == 2
        assert report.totals["failed"] == 0

    def test_each_row_carries_the_split_error(self, tiny_profile):
        report = outlier_driver.run(tiny_profile, CPU, seed=1)

        row = report.of_status("PASS")[0]

        for key in (
            "relative_l2_percentage",
            "non_outlier_relative_l2_percentage",
            "cosine_similarity",
            "collapse_percentage",
            "bits_per_weight",
            "quantization_ms",
            "dequantization_ms",
        ):
            assert key in row

    def test_the_weight_percentiles_are_recorded(self, tiny_profile):
        report = outlier_driver.run(tiny_profile, CPU, seed=1)
        row = report.of_status("PASS")[0]
        assert any(key.startswith("weight_p") for key in row)

    def test_the_latency_measurements_are_preserved(self, tiny_profile):
        """Q10.7's numbers must still be reported alongside Q10.8's."""
        report = outlier_driver.run(tiny_profile, CPU, seed=1)
        row = report.of_status("PASS")[0]
        assert row["quantization_ms"] > 0
        assert row["dequantization_ms"] > 0

    def test_an_unsupported_format_is_skipped_not_failed(self, tiny_profile, monkeypatch):
        monkeypatch.setattr(
            outlier_driver.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "no backend support",
        )

        report = outlier_driver.run(tiny_profile, CPU, seed=1)

        assert report.totals["skipped"] == 2
        assert report.totals["successful"] == 0

    def test_an_implementation_error_is_a_failure(self, tiny_profile, monkeypatch):
        monkeypatch.setattr(
            outlier_driver,
            "run_case",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        report = outlier_driver.run(tiny_profile, CPU, seed=1)

        assert report.totals["failed"] == 2
        assert "boom" in report.of_status("FAILED")[0]["reason"]

    def test_every_granularity_sees_the_same_tensor(self, tiny_profile, monkeypatch):
        seen = []
        real = outlier_driver.run_case

        def record(workload, *args, **kwargs):
            seen.append(workload.weights)
            return real(workload, *args, **kwargs)

        monkeypatch.setattr(outlier_driver, "run_case", record)

        outlier_driver.run(tiny_profile, CPU, seed=1)

        assert len(seen) == 2
        assert torch.equal(seen[0], seen[1])

    def test_the_settings_are_recorded(self, tiny_profile):
        report = outlier_driver.run(tiny_profile, CPU, seed=5)
        assert report.seed == 5
        assert report.settings["device"] == "cpu"
        assert report.settings["measured_iterations"] == 1

    def test_main_runs_end_to_end(self, capsys, tmp_path):
        report = outlier_driver.main(
            [
                "--profile",
                "smoke",
                "--device",
                "cpu",
                "--json",
                str(tmp_path / "out.json"),
                "--csv",
                str(tmp_path / "out.csv"),
            ]
        )

        out = capsys.readouterr().out

        assert "OUTLIER SENSITIVITY" in out
        assert "Total tests:" in out
        assert report.totals["failed"] == 0

        payload = json.loads((tmp_path / "out.json").read_text())
        assert payload["name"] == "q10.8-outlier-sensitivity"
        assert (tmp_path / "out.csv").exists()

    def test_main_exits_nonzero_on_failure(self, monkeypatch):
        monkeypatch.setattr(
            outlier_driver,
            "run_case",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        with pytest.raises(SystemExit) as exit_info:
            outlier_driver.main(["--profile", "smoke", "--device", "cpu"])

        assert exit_info.value.code == 1

    def test_the_summary_groups_by_workload(self, capsys):
        profile = get_profile("smoke")
        report = outlier_driver.run(profile, CPU, seed=1)

        outlier_driver.print_summary(report)

        out = capsys.readouterr().out
        assert "Workload:" in out

    def test_an_empty_report_prints_no_summary(self, capsys):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
            BenchmarkReport,
        )

        outlier_driver.print_summary(BenchmarkReport(name="x", profile="smoke"))
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Q10.10 driver
# ---------------------------------------------------------------------------

class TestModelDriver:

    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return CausalLM(layers=3, tie_weights=True)

    def test_weight_statistics_describe_the_distribution(self):
        statistics = model_driver.weight_statistics(torch.randn(256))

        for key in ("minimum", "maximum", "mean", "standard_deviation"):
            assert key in statistics

        percentiles = [key for key in statistics if key.startswith("p")]
        assert len(percentiles) == len(model_driver.WEIGHT_PERCENTILES)

    def test_the_percentiles_are_ordered(self):
        statistics = model_driver.weight_statistics(torch.randn(1024))
        values = [
            statistics[f"p{rank:g}"]
            for rank in model_driver.WEIGHT_PERCENTILES
        ]
        assert values == sorted(values)

    def test_a_single_element_has_no_deviation(self):
        assert (
            model_driver.weight_statistics(torch.tensor([1.0]))[
                "standard_deviation"
            ]
            == 0.0
        )

    def test_a_run_over_the_synthetic_model(self, model, tiny_profile):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        assert report.totals["failed"] == 0
        assert report.totals["successful"] == 14  # 7 projections x 2 modes
        assert report.model["transformer_layers"] == 3

    def test_the_tied_head_is_reported_and_not_benchmarked(
        self, model, tiny_profile
    ):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        assert report.model["tied_tensors"] == 1
        assert report.model["tied_names"] == ["lm_head.weight"]

        benchmarked = {row["name"] for row in report.of_status("PASS")}
        assert "lm_head.weight" not in benchmarked

    def test_tied_parameters_are_not_double_counted(self, model, tiny_profile):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        assert (
            report.model["parameters_including_tied"]
            > report.model["unique_parameters"]
        )

    def test_only_the_selected_layer_is_benchmarked(self, model, tiny_profile):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        layers = {row["layer_index"] for row in report.of_status("PASS")}
        assert layers == {0}

    def test_each_row_carries_every_required_field(self, model, tiny_profile):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")
        row = report.of_status("PASS")[0]

        for key in (
            "name",
            "layer_index",
            "component",
            "shape",
            "source_dtype",
            "parameters",
            "precision",
            "granularity",
            "scale_dtype",
            "payload_bytes",
            "metadata_bytes",
            "padding_elements",
            "total_bytes",
            "compression_ratio",
            "memory_reduction_percentage",
            "bits_per_weight",
            "mae",
            "max_error",
            "rmse",
            "relative_l2_percentage",
            "cosine_similarity",
            "quantization_ms",
            "dequantization_ms",
            "peak_memory_bytes",
            "memory_backend",
            "peak_is_measured",
        ):
            assert key in row, key

        assert any(key.startswith("weight_p") for key in row)

    def test_the_original_weights_are_not_modified(self, model, tiny_profile):
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter, before[name]), name

    def test_an_unsupported_format_is_skipped(self, model, tiny_profile, monkeypatch):
        monkeypatch.setattr(
            model_driver.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "no backend support",
        )

        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        assert report.totals["successful"] == 0
        assert report.totals["skipped"] == 14

    def test_an_implementation_error_is_a_failure(
        self, model, tiny_profile, monkeypatch
    ):
        monkeypatch.setattr(
            model_driver,
            "run_case",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        assert report.totals["failed"] == 14

    def test_the_discovery_summary_is_printed(self, model, tiny_profile, capsys):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        model_driver.print_discovery(report)

        out = capsys.readouterr().out
        assert "transformer layers      3" in out
        assert "tied tensors" in out
        assert "components found" in out

    def test_the_comparisons_are_printed(self, model, tiny_profile, capsys):
        report = model_driver.run(model, tiny_profile, CPU, 1, "synthetic")

        model_driver.print_comparisons(report)

        out = capsys.readouterr().out
        assert "PER-WEIGHT RESULTS" in out
        assert "BY COMPONENT" in out

    def test_no_comparisons_without_results(self, capsys):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
            BenchmarkReport,
        )

        model_driver.print_comparisons(
            BenchmarkReport(name="x", profile="smoke")
        )
        assert capsys.readouterr().out == ""

    def test_main_refuses_an_unsupported_source_precision(self, monkeypatch):
        """Explicit, rather than silently relocating to the CPU."""
        monkeypatch.setattr(
            model_driver.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "float64 is not implemented on mps",
        )

        with pytest.raises(SystemExit, match="Cannot load"):
            model_driver.main(
                ["--device", "cpu", "--source-precision", "fp64"]
            )

    def test_main_runs_against_a_patched_loader(
        self, model, monkeypatch, tmp_path, capsys
    ):
        """The whole driver, without a download."""

        def fake_load(model_id, device, precision, quantization=None):
            return LoadedModel(
                model=model,
                config=None,
                device=device,
                precision=precision,
                parameter_count=sum(p.numel() for p in model.parameters()),
                weight_memory_bytes=0,
                loading_time_seconds=0.01,
            )

        monkeypatch.setattr(model_driver.ModelLoader, "load", fake_load)

        report = model_driver.main(
            [
                "--profile",
                "smoke",
                "--device",
                "cpu",
                "--model",
                "synthetic/tiny",
                "--source-precision",
                "fp32",
                "--json",
                str(tmp_path / "model.json"),
                "--csv",
                str(tmp_path / "model.csv"),
            ]
        )

        out = capsys.readouterr().out

        assert "MODEL: synthetic/tiny" in out
        assert "PER-WEIGHT RESULTS" in out
        assert report.totals["failed"] == 0

        payload = json.loads((tmp_path / "model.json").read_text())
        assert payload["model"]["model_id"] == "synthetic/tiny"
        assert (tmp_path / "model.csv").exists()

    def test_list_only_skips_the_quantization_tables(
        self, model, monkeypatch, capsys
    ):
        def fake_load(model_id, device, precision, quantization=None):
            return LoadedModel(
                model=model,
                config=None,
                device=device,
                precision=precision,
                parameter_count=1,
                weight_memory_bytes=0,
                loading_time_seconds=0.0,
            )

        monkeypatch.setattr(model_driver.ModelLoader, "load", fake_load)

        model_driver.main(
            ["--profile", "smoke", "--device", "cpu", "--list-only"]
        )

        out = capsys.readouterr().out
        assert "MODEL:" in out
        assert "PER-WEIGHT RESULTS" not in out

    def test_an_explicit_layer_list_overrides_the_profile(
        self, model, monkeypatch, capsys
    ):
        def fake_load(model_id, device, precision, quantization=None):
            return LoadedModel(
                model=model,
                config=None,
                device=device,
                precision=precision,
                parameter_count=1,
                weight_memory_bytes=0,
                loading_time_seconds=0.0,
            )

        monkeypatch.setattr(model_driver.ModelLoader, "load", fake_load)

        report = model_driver.main(
            [
                "--profile",
                "smoke",
                "--device",
                "cpu",
                "--layers",
                "1,2",
                "--list-only",
            ]
        )
        capsys.readouterr()

        assert report.settings["selected_layers"] == [1, 2]

    def test_main_exits_nonzero_when_a_case_fails(
        self, model, monkeypatch, capsys
    ):
        def fake_load(model_id, device, precision, quantization=None):
            return LoadedModel(
                model=model,
                config=None,
                device=device,
                precision=precision,
                parameter_count=1,
                weight_memory_bytes=0,
                loading_time_seconds=0.0,
            )

        monkeypatch.setattr(model_driver.ModelLoader, "load", fake_load)
        monkeypatch.setattr(
            model_driver,
            "run_case",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        with pytest.raises(SystemExit) as exit_info:
            model_driver.main(["--profile", "smoke", "--device", "cpu"])

        capsys.readouterr()
        assert exit_info.value.code == 1

    def test_the_defaults_name_the_specified_model(self):
        assert model_driver.DEFAULT_MODEL == "Qwen/Qwen2.5-0.5B"
        assert model_driver.DEFAULT_SOURCE_PRECISION is PrecisionType.FP16


# ---------------------------------------------------------------------------
# FP8 native-vs-software driver
# ---------------------------------------------------------------------------

class TestFp8BackendDriver:

    @pytest.fixture
    def fp8_profile(self):
        """Small enough for a unit test, large enough to time."""
        profile = get_profile("smoke")

        return type(profile)(
            **{
                **profile.__dict__,
                "synthetic_shapes": ((16, 32),),
                "warmup_iterations": 0,
                "measured_iterations": 1,
            }
        )

    def test_a_run_covers_every_format_and_backend(self, fp8_profile):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        # Four formats, two backends, one device.
        assert report.totals["total"] == 8
        assert report.totals["failed"] == 0

        assert {row["backend"] for row in report.rows} == {"native", "software"}

    def test_every_passing_row_matched_the_native_bytes(self, fp8_profile):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        for row in report.of_status("PASS"):
            assert row["matches_cpu_native_bytes"] is True

    def test_a_row_carries_latency_memory_and_error(self, fp8_profile):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        row = report.of_status("PASS")[0]

        for field in (
            "encode_cold_start_ms",
            "encode_median_ms",
            "encode_p99_ms",
            "decode_cold_start_ms",
            "decode_median_ms",
            "bits_per_weight",
            "compression_ratio",
            "payload_bytes",
            "peak_increase_bytes",
            "peak_is_measured",
            "peak_methodology",
            "mae",
            "max_error",
            "rmse",
            "relative_l2_percentage",
            "cosine_similarity",
            "payload_dtype",
        ):
            assert field in row, field

        assert row["bits_per_weight"] == pytest.approx(8.0)
        assert row["compression_ratio"] == pytest.approx(4.0)

    def test_cold_start_is_reported_separately_from_steady_state(
        self, fp8_profile
    ):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        for row in report.of_status("PASS"):
            assert row["encode_cold_start_ms"] > 0
            assert row["encode_median_ms"] > 0
            assert row["encode_cold_start_overhead_ms"] == pytest.approx(
                row["encode_cold_start_ms"] - row["encode_median_ms"]
            )

    def test_both_backends_reconstruct_identically(self, fp8_profile):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        by_case = {
            (row["precision"], row["backend"]): row
            for row in report.of_status("PASS")
        }

        for precision in {key[0] for key in by_case}:

            native = by_case[(precision, "native")]
            software = by_case[(precision, "software")]

            assert native["mae"] == software["mae"]
            assert native["rmse"] == software["rmse"]
            assert native["max_error"] == software["max_error"]

    def test_a_missing_native_kernel_is_skipped_not_failed(
        self, fp8_profile, monkeypatch
    ):
        monkeypatch.setattr(
            fp8_driver.Fp8Codec,
            "support",
            fp8_driver.Fp8Codec.support,
        )

        from custom_lllm_infereence_engine.engine.quantization.fp8.native import (
            NativeFp8Backend,
        )

        monkeypatch.setattr(
            NativeFp8Backend,
            "unavailable_reason",
            lambda self, device: "no kernel here",
        )

        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        skipped = report.of_status("SKIPPED")

        assert len(skipped) == 4
        assert all(row["backend"] == "native" for row in skipped)
        assert all(row["reason"] == "no kernel here" for row in skipped)
        assert report.totals["failed"] == 0

    def test_an_implementation_error_is_a_failure(
        self, fp8_profile, monkeypatch
    ):
        from custom_lllm_infereence_engine.engine.quantization.fp8.software import (
            SoftwareFp8Backend,
        )

        def explode(self, values):
            raise RuntimeError("encoder broke")

        monkeypatch.setattr(SoftwareFp8Backend, "encode", explode)

        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        failures = report.of_status("FAILED")

        assert len(failures) == 4
        assert all("encoder broke" in row["reason"] for row in failures)

    def test_bytes_differing_from_native_is_a_failure(
        self, fp8_profile, monkeypatch
    ):
        """A fast but wrong encoder must not be reported as a result."""
        from custom_lllm_infereence_engine.engine.quantization.fp8.software import (
            SoftwareFp8Backend,
        )

        real_encode = SoftwareFp8Backend.encode

        def off_by_one(self, values):
            return real_encode(self, values) + 1

        monkeypatch.setattr(SoftwareFp8Backend, "encode", off_by_one)

        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        failures = report.of_status("FAILED")

        assert len(failures) == 4
        assert all(row["backend"] == "software" for row in failures)
        assert all(
            "differ from the native CPU conversion" in row["reason"]
            for row in failures
        )

    def test_the_settings_record_the_comparison_and_the_caveat(
        self, fp8_profile
    ):
        report = fp8_driver.run(fp8_profile, [CPU], seed=1)

        assert "native CPU" in report.settings["comparison"]
        assert "no inference is measured" in report.settings["caveat"]
        assert report.settings["devices"] == ["cpu"]
        assert report.seed == 1

    def test_available_devices_honours_an_explicit_choice(self):
        assert fp8_driver.available_devices("cpu") == [torch.device("cpu")]

    def test_available_devices_always_includes_the_cpu(self):
        devices = fp8_driver.available_devices(None)

        assert torch.device("cpu") in devices
        assert len(devices) == 1 + torch.backends.mps.is_available() + (
            torch.cuda.is_available()
        )

    def test_reference_codes_returns_none_without_a_cpu_kernel(
        self, monkeypatch
    ):
        from custom_lllm_infereence_engine.engine.quantization.fp8.native import (
            NativeFp8Backend,
        )

        monkeypatch.setattr(
            NativeFp8Backend,
            "unavailable_reason",
            lambda self, device: "no kernel",
        )

        codec = fp8_driver.Fp8Codec(PrecisionType.FP8_E4M3)

        assert fp8_driver.reference_codes(torch.randn(4), codec) is None

    def test_main_runs_end_to_end(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setattr(
            fp8_driver,
            "get_profile",
            lambda name: type(get_profile("smoke"))(
                **{
                    **get_profile("smoke").__dict__,
                    "synthetic_shapes": ((16, 32),),
                    "warmup_iterations": 0,
                    "measured_iterations": 1,
                }
            ),
        )

        json_path = tmp_path / "fp8.json"
        csv_path = tmp_path / "fp8.csv"

        report = fp8_driver.main(
            [
                "--profile",
                "smoke",
                "--device",
                "cpu",
                "--json",
                str(json_path),
                "--csv",
                str(csv_path),
            ]
        )

        output = capsys.readouterr().out

        assert "FP8 NATIVE vs SOFTWARE CONVERSION" in output
        assert "no FP8 arithmetic and no inference is measured" in output
        assert "CONVERSION LATENCY" in output
        assert "NATIVE vs SOFTWARE" in output

        assert report.totals["failed"] == 0

        written = json.loads(json_path.read_text())

        assert written["name"] == "fp8_backends"
        assert written["totals"]["failed"] == 0
        assert csv_path.read_text().startswith("case,")

    def test_main_exits_nonzero_on_failure(self, monkeypatch):
        from custom_lllm_infereence_engine.engine.quantization.fp8.software import (
            SoftwareFp8Backend,
        )

        monkeypatch.setattr(
            fp8_driver,
            "get_profile",
            lambda name: type(get_profile("smoke"))(
                **{
                    **get_profile("smoke").__dict__,
                    "synthetic_shapes": ((8, 8),),
                    "warmup_iterations": 0,
                    "measured_iterations": 1,
                }
            ),
        )

        def explode(self, values):
            raise RuntimeError("broken")

        monkeypatch.setattr(SoftwareFp8Backend, "encode", explode)

        with pytest.raises(SystemExit):
            fp8_driver.main(["--device", "cpu"])

    def test_the_summary_tolerates_an_empty_report(self, capsys):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
            BenchmarkReport,
        )

        fp8_driver.print_summary(BenchmarkReport(name="empty", profile="smoke"))

        output = capsys.readouterr().out

        assert "(no rows)" in output

    def test_the_comparison_table_handles_a_software_only_device(self, capsys):
        fp8_driver.native_versus_software(
            [
                {
                    "case": "fp8_e5m2/software/mps",
                    "precision": "fp8_e5m2",
                    "device": "mps",
                    "backend": "software",
                    "encode_median_ms": 1.0,
                    "decode_median_ms": 0.5,
                    "matches_cpu_native_bytes": True,
                }
            ]
        )

        output = capsys.readouterr().out

        assert "SOFTWARE ONLY" in output
        assert "fp8_e5m2/software/mps" in output

    def test_a_zero_native_measurement_does_not_divide(self, capsys):
        """A clock too coarse to resolve the native call must not crash."""
        fp8_driver.native_versus_software(
            [
                {
                    "case": "fp8_e4m3/native/cpu",
                    "precision": "fp8_e4m3",
                    "device": "cpu",
                    "backend": "native",
                    "encode_median_ms": 0.0,
                    "matches_cpu_native_bytes": True,
                },
                {
                    "case": "fp8_e4m3/software/cpu",
                    "precision": "fp8_e4m3",
                    "device": "cpu",
                    "backend": "software",
                    "encode_median_ms": 1.0,
                    "matches_cpu_native_bytes": True,
                },
            ]
        )

        assert "x slower" in capsys.readouterr().out
