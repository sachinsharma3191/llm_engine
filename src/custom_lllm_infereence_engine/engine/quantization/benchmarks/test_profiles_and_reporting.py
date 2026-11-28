"""Coverage for benchmark profiles and report writing."""

import csv
import json

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks.profiles import (
    BenchmarkProfile,
    ProfileName,
    get_profile,
    granularity_set,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    FAILED,
    PASS,
    SKIPPED,
    BenchmarkReport,
    environment_metadata,
    print_table,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)


class TestProfiles:

    @pytest.mark.parametrize("name", list(ProfileName))
    def test_every_profile_builds(self, name):
        profile = get_profile(name)
        assert isinstance(profile, BenchmarkProfile)
        assert profile.name is name

    @pytest.mark.parametrize("name", ["smoke", "standard", "exhaustive"])
    def test_profiles_resolve_by_string(self, name):
        assert get_profile(name).name.value == name

    def test_an_unknown_profile_is_refused(self):
        with pytest.raises(ValueError, match="Unknown profile"):
            get_profile("gigantic")

    def test_the_rejection_lists_the_choices(self):
        with pytest.raises(ValueError) as exc:
            get_profile("gigantic")
        assert "smoke" in str(exc.value)

    def test_smoke_is_small(self):
        profile = get_profile("smoke")
        assert profile.synthetic_shapes == ((64, 128),)
        assert profile.measured_iterations <= 3
        assert profile.layer_selection == "first"

    def test_standard_covers_the_ends_of_the_model(self):
        assert get_profile("standard").layer_selection == "ends"

    def test_exhaustive_covers_every_layer_and_the_outlier_sweep(self):
        profile = get_profile("exhaustive")
        assert profile.layer_selection == "all"
        assert len(profile.outlier_specs) > 20

    def test_the_profiles_grow_in_that_order(self):
        smoke = get_profile("smoke")
        standard = get_profile("standard")
        exhaustive = get_profile("exhaustive")

        assert smoke.case_estimate < standard.case_estimate
        assert standard.case_estimate < exhaustive.case_estimate

    def test_the_exhaustive_sweep_covers_the_required_multipliers(self):
        multipliers = {
            spec.magnitude_multiplier
            for spec in get_profile("exhaustive").outlier_specs
        }
        for required in (2.0, 5.0, 10.0, 50.0, 100.0):
            assert required in multipliers

    def test_the_exhaustive_sweep_covers_the_required_percentages(self):
        percentages = {
            spec.outlier_percentage
            for spec in get_profile("exhaustive").outlier_specs
        }
        for required in (0.0, 0.1, 1.0, 5.0):
            assert required in percentages

    def test_the_exhaustive_group_sizes(self):
        labels = {label for label, _config in get_profile("exhaustive").granularities}
        for size in (32, 64, 128, 256):
            assert f"group_{size}" in labels

    @pytest.mark.parametrize("name", list(ProfileName))
    def test_every_precision_in_every_profile_is_real(self, name):
        for precision in get_profile(name).precisions:
            assert isinstance(QuantizerRegistry.get(precision), object)

    @pytest.mark.parametrize("name", list(ProfileName))
    def test_the_source_dtype_is_a_float(self, name):
        assert get_profile(name).source_dtype.is_floating_point

    def test_granularity_set_always_includes_the_two_coarse_modes(self):
        labels = [label for label, _config in granularity_set([32])]
        assert labels == ["per_tensor", "per_channel", "group_32"]

    def test_profiles_are_immutable(self):
        with pytest.raises(Exception):
            get_profile("smoke").measured_iterations = 100


class TestEnvironmentMetadata:

    def test_it_records_what_is_needed_to_reproduce_a_run(self):
        metadata = environment_metadata(seed=7)

        assert metadata["torch_version"] == torch.__version__
        assert metadata["random_seed"] == 7
        assert metadata["devices"]["cpu"] is True
        assert "timestamp_utc" in metadata
        assert "platform" in metadata

    def test_the_accelerators_are_reported(self):
        devices = environment_metadata()["devices"]
        assert devices["mps"] == torch.backends.mps.is_available()
        assert devices["cuda"] == torch.cuda.is_available()

    def test_a_missing_seed_is_recorded_as_none(self):
        assert environment_metadata()["random_seed"] is None


class TestReport:

    def test_rows_are_counted_by_status(self):
        report = BenchmarkReport(name="x", profile="smoke")

        report.add_pass(case="a", value=1)
        report.add_skip("unsupported", case="b")
        report.add_failure(RuntimeError("boom"), case="c")

        assert report.totals == {
            "total": 3,
            "successful": 1,
            "skipped": 1,
            "failed": 1,
        }

    def test_a_skip_records_its_reason(self):
        report = BenchmarkReport(name="x", profile="smoke")
        report.add_skip("no backend support", case="b")
        assert report.of_status(SKIPPED)[0]["reason"] == "no backend support"

    def test_a_failure_records_the_exception_type(self):
        report = BenchmarkReport(name="x", profile="smoke")
        report.add_failure(ValueError("bad"), case="c")
        assert report.of_status(FAILED)[0]["reason"] == "ValueError: bad"

    def test_a_row_without_a_valid_status_is_refused(self):
        report = BenchmarkReport(name="x", profile="smoke")
        with pytest.raises(ValueError, match="status must be one of"):
            report.add({"case": "a", "status": "MAYBE"})

    def test_a_row_with_no_status_is_refused(self):
        report = BenchmarkReport(name="x", profile="smoke")
        with pytest.raises(ValueError, match="status must be one of"):
            report.add({"case": "a"})

    def test_an_empty_report_has_zero_totals(self):
        report = BenchmarkReport(name="x", profile="smoke")
        assert report.totals["total"] == 0

    def test_as_dict_carries_the_environment_and_settings(self):
        report = BenchmarkReport(
            name="x", profile="smoke", seed=3, settings={"device": "cpu"}
        )
        report.add_pass(case="a")

        payload = report.as_dict()

        assert payload["name"] == "x"
        assert payload["profile"] == "smoke"
        assert payload["environment"]["random_seed"] == 3
        assert payload["settings"]["device"] == "cpu"
        assert payload["totals"]["successful"] == 1

    def test_the_totals_are_printed_with_the_reasons(self, capsys):
        report = BenchmarkReport(name="x", profile="smoke")
        report.add_pass(case="a")
        report.add_skip("no support", case="b")
        report.add_failure(RuntimeError("boom"), case="c")

        report.print_totals()

        out = capsys.readouterr().out
        assert "Total tests: 3" in out
        assert "Successful:  1" in out
        assert "SKIPPED: b - no support" in out
        assert "FAILED: c - RuntimeError: boom" in out


class TestWriting:

    @pytest.fixture
    def report(self):
        report = BenchmarkReport(name="x", profile="smoke", seed=1)
        report.add_pass(case="a", value=1.5, name="first")
        report.add_skip("unsupported", case="b")
        return report

    def test_json_round_trips(self, report, tmp_path):
        path = tmp_path / "report.json"
        report.write_json(path)

        payload = json.loads(path.read_text())

        assert payload["totals"]["total"] == 2
        assert payload["rows"][0]["value"] == 1.5
        assert payload["environment"]["torch_version"] == torch.__version__

    def test_json_handles_values_that_are_not_plain_types(self, tmp_path):
        report = BenchmarkReport(name="x", profile="smoke")
        report.add_pass(case="a", dtype=torch.float32, device=torch.device("cpu"))

        path = tmp_path / "report.json"
        report.write_json(path)

        payload = json.loads(path.read_text())
        assert payload["rows"][0]["dtype"] == "torch.float32"

    def test_csv_columns_are_the_union_of_every_row(self, report, tmp_path):
        """A skipped row must still line up with a successful one."""
        path = tmp_path / "report.csv"
        report.write_csv(path)

        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 2
        assert set(rows[0]) == set(rows[1])
        assert "reason" in rows[0]
        assert rows[0]["reason"] == ""
        assert rows[1]["reason"] == "unsupported"

    def test_csv_preserves_the_first_seen_column_order(self, tmp_path):
        report = BenchmarkReport(name="x", profile="smoke")
        report.add_pass(case="a", alpha=1, beta=2)

        path = tmp_path / "report.csv"
        report.write_csv(path)

        header = path.read_text().splitlines()[0]
        assert header.startswith("case,alpha,beta")

    def test_an_empty_report_writes_no_csv(self, tmp_path):
        path = tmp_path / "empty.csv"
        BenchmarkReport(name="x", profile="smoke").write_csv(path)
        assert not path.exists()

    def test_an_empty_report_still_writes_json(self, tmp_path):
        path = tmp_path / "empty.json"
        BenchmarkReport(name="x", profile="smoke").write_json(path)
        assert json.loads(path.read_text())["totals"]["total"] == 0


class TestTable:

    def test_no_rows_says_so(self, capsys):
        print_table([], [("a", "A", "")])
        assert "(no rows)" in capsys.readouterr().out

    def test_columns_are_sized_from_the_data(self, capsys):
        rows = [{"case": "a-very-long-case-name", "value": 1.23456}]
        print_table(rows, [("case", "case", ""), ("value", "value", ".2f")])

        lines = capsys.readouterr().out.splitlines()

        assert "a-very-long-case-name" in lines[2]
        assert "1.23" in lines[2]
        # The rule matches the header width.
        assert len(lines[1]) == len(lines[0])

    def test_a_missing_value_renders_as_a_dash(self, capsys):
        print_table([{"a": None}], [("a", "A", ".2f")])
        assert "-" in capsys.readouterr().out

    def test_an_unformattable_value_falls_back_to_text(self, capsys):
        print_table([{"a": "text"}], [("a", "A", ".2f")])
        assert "text" in capsys.readouterr().out

    def test_a_column_without_a_format(self, capsys):
        print_table([{"a": 12}], [("a", "A", "")])
        assert "12" in capsys.readouterr().out
