"""The Q10.11 and Q10.12 drivers, run end to end against the synthetic model.

Nothing here downloads a model: every run uses ``--model synthetic`` and the
local corpus, so the default suite stays offline. What is tested is the parts
of a driver that only appear when something goes wrong or is unusual — a
skipped case, a failing case, an empty report, a truncating token budget, a
sliding-window run with a real tokenizer — because those are the paths a
successful smoke run never visits and a real matrix eventually does.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import model_evaluation
from custom_lllm_infereence_engine.engine.evaluation.logits_divergence import (
    DivergenceMetric,
    LogitsDivergenceConfig,
)
from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
    skipped_result,
)
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    benchmark_logits_divergence as divergence_driver,
    benchmark_perplexity as perplexity_driver,
    model_quality,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    BenchmarkReport,
)

CPU = torch.device("cpu")

# One document, one group size: enough to exercise a driver, small enough to
# run inside a unit test.
SMALLEST = [
    "--model", "synthetic",
    "--device", "cpu",
    "--mode", "smoke",
    "--dataset", "smoke",
    "--max-documents", "1",
    "--sequence-length", "16",
    "--group-size", "64",
]


def divergence_arguments(*extra):
    return divergence_driver.parse_arguments(SMALLEST + list(extra))


def perplexity_arguments(*extra):
    # The perplexity driver has no --group-size filter on its matrix.
    options = [item for item in SMALLEST if item not in ("--group-size", "64")]
    return perplexity_driver.parse_arguments(options + list(extra))


def a_skipped_result():
    return skipped_result(
        PrecisionType.FP64,
        "torch.float64 is not implemented on this backend",
        CPU,
        "synthetic",
        granularity="direct",
    )


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

class TestDivergenceRows:

    def test_a_skipped_result_becomes_a_skipped_row(self):
        rows = divergence_driver.build_rows([a_skipped_result()], (1, 5))

        assert len(rows) == 1
        assert rows[0]["status"] == "SKIPPED"
        assert "float64" in rows[0]["reason"]

    def test_a_skipped_row_still_names_its_case(self):
        row = divergence_driver.build_rows([a_skipped_result()], (1,))[0]

        assert row["precision"] == "fp64"
        assert row["granularity"] == "direct"
        assert row["device"] == "cpu"

    def test_a_passing_row_carries_the_metrics(self):
        report = divergence_driver.run(divergence_arguments())

        row = report.of_status("PASS")[0]

        for key in (
            "logits_mae",
            "logits_rmse",
            "max_absolute_error",
            "relative_l2",
            "cosine_similarity",
            "forward_kl_mean",
            "jensen_shannon_mean",
            "top1_agreement",
        ):
            assert key in row

    def test_the_per_position_medians_are_reported(self):
        report = divergence_driver.run(divergence_arguments())

        row = report.of_status("PASS")[0]

        # Distinct from the means: the median of per-position divergences
        # answers a different question than the mean of them.
        assert "forward_kl_median" in row
        assert "jensen_shannon_median" in row

    def test_metrics_that_were_not_computed_leave_no_median(self):
        results = model_quality.evaluate_matrix(
            model_quality.build_synthetic_model(seed=0),
            model_quality.prepare_synthetic_inputs(
                model_quality.corpus_module.smoke_corpus().documents[:1],
                16,
                CPU,
            ),
            CPU,
            "smoke",
            model_evaluation.ModelQualityConfig(
                compute_perplexity=False,
                divergence=LogitsDivergenceConfig(
                    metrics=frozenset({DivergenceMetric.MAE}),
                    top_k=(1,),
                ),
            ),
            "synthetic",
            cases=[(PrecisionType.INT8, "group_64", model_quality._group(64))],
        )

        row = divergence_driver.build_rows(results, (1,))[0]

        assert "forward_kl_median" not in row

    def test_peak_memory_is_reported_when_profiled(self):
        report = divergence_driver.run(
            divergence_arguments("--profile-memory")
        )

        row = report.of_status("PASS")[0]

        assert "peak_increase_bytes" in row
        assert "peak_is_measured" in row

    def test_peak_memory_is_absent_when_not_profiled(self):
        report = divergence_driver.run(divergence_arguments())

        assert "peak_increase_bytes" not in report.of_status("PASS")[0]


class TestPerplexityRows:

    def test_a_skipped_result_becomes_a_skipped_row(self):
        rows = perplexity_driver.build_rows([a_skipped_result()])

        assert rows[0]["status"] == "SKIPPED"
        assert "float64" in rows[0]["reason"]


# ---------------------------------------------------------------------------
# Corpus totals
# ---------------------------------------------------------------------------

def total_row(**overrides):
    row = {
        "case": "int8/group_64",
        "device": "cpu",
        "reference_total_nll": 10.0,
        "candidate_total_nll": 12.0,
        "valid_targets": 10,
        "candidate_perplexity": math.e,
        "effective_bits_per_weight": 8.5,
        "compression_ratio": 3.2,
    }
    row.update(overrides)
    return row


class TestCorpusTotals:

    def test_the_sums_are_accumulated_before_exponentiating(self):
        totals = perplexity_driver.corpus_totals(
            [
                total_row(reference_total_nll=10.0, valid_targets=10),
                total_row(reference_total_nll=30.0, valid_targets=30),
            ]
        )

        assert len(totals) == 1
        # (10 + 30) / (10 + 30), not the mean of 1.0 and 1.0 weighted wrongly.
        assert totals[0]["reference_mean_nll"] == pytest.approx(1.0)
        assert totals[0]["tokens"] == 40
        assert totals[0]["documents"] == 2

    def test_a_case_with_no_scored_tokens_is_left_out(self):
        # A perplexity over zero tokens is not a number; the row is dropped
        # rather than reported as 1.0 or NaN.
        assert perplexity_driver.corpus_totals(
            [total_row(valid_targets=0)]
        ) == []

    def test_a_document_without_a_perplexity_is_left_out_of_the_macro_mean(
        self,
    ):
        totals = perplexity_driver.corpus_totals(
            [
                total_row(candidate_perplexity=None),
                total_row(candidate_perplexity=4.0),
            ]
        )

        assert totals[0]["macro_average_document_perplexity"] == (
            pytest.approx(4.0)
        )

    def test_each_case_and_device_is_its_own_bucket(self):
        totals = perplexity_driver.corpus_totals(
            [
                total_row(case="int8/group_64"),
                total_row(case="int4/group_64"),
            ]
        )

        assert {row["case"] for row in totals} == {
            "int8/group_64",
            "int4/group_64",
        }


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

class TestDivergenceRun:

    def test_a_smoke_run_passes_every_case(self):
        report = divergence_driver.run(divergence_arguments())

        assert report.totals["total"] > 0
        assert report.totals["failed"] == 0

    def test_the_settings_record_what_was_run(self):
        report = divergence_driver.run(divergence_arguments())

        assert report.settings["model_id"] == "synthetic"
        assert report.settings["group_size_filter"] == 64
        assert report.settings["model_kind"] == "synthetic"
        assert len(
            report.settings["corpus"]["fingerprint"]["sha256"]
        ) == 64

    def test_a_token_budget_is_recorded_on_the_report(self):
        report = divergence_driver.run(
            divergence_arguments("--max-tokens", "8")
        )

        budget = report.settings["token_budget"]

        assert budget["max_tokens"] == 8
        assert budget["batches_kept"] >= 1

    def test_no_budget_leaves_the_setting_absent(self):
        report = divergence_driver.run(divergence_arguments())

        assert "token_budget" not in report.settings

    def test_an_unsupported_case_is_reported_as_a_skip(self, monkeypatch):
        # Nothing in the smoke matrix is unsupported on the CPU, so the
        # unsupported verdict is injected to reach the reporting path.
        monkeypatch.setattr(
            model_quality,
            "supported_on",
            lambda precision, device, granularity: "injected: unsupported",
        )

        report = divergence_driver.run(divergence_arguments())

        assert report.totals["skipped"] == report.totals["total"]
        assert report.of_status("PASS") == []


class TestPerplexityRun:

    def test_a_smoke_run_passes_every_case(self):
        report = perplexity_driver.run(perplexity_arguments())

        assert report.totals["total"] > 0
        assert report.totals["failed"] == 0

    def test_a_token_budget_is_recorded_on_the_report(self):
        report = perplexity_driver.run(
            perplexity_arguments("--max-tokens", "8")
        )

        assert report.settings["token_budget"]["max_tokens"] == 8

    def test_an_unsupported_case_is_reported_as_a_skip(self, monkeypatch):
        monkeypatch.setattr(
            model_quality,
            "supported_on",
            lambda precision, device, granularity: "injected: unsupported",
        )

        report = perplexity_driver.run(perplexity_arguments())

        assert report.totals["skipped"] == report.totals["total"]


class TestWindowedRun:

    def test_windows_score_the_corpus_once(self):
        report = perplexity_driver.run_windowed(
            perplexity_arguments("--context-length", "8", "--stride", "4")
        )

        assert report.totals["total"] > 0
        assert report.totals["failed"] == 0

        row = report.of_status("PASS")[0]

        assert row["context_length"] == 8
        assert row["stride"] == 4
        # An overlapping stride scores every eligible target exactly once.
        assert row["boundary_exclusions"] == 0
        assert row["duplicate_scores"] == 0
        assert row["scored_targets"] == row["eligible_targets"]
        assert row["reprocessing_factor"] > 1.0

    def test_a_real_tokenizer_is_used_when_one_is_loaded(self, monkeypatch):
        """The tokenizer branch, with the download stubbed out."""

        class FakeTokenizer:
            def __call__(self, text, return_tensors):
                length = max(len(text.split()), 2)
                return {
                    "input_ids": torch.arange(
                        length, dtype=torch.long
                    ).reshape(1, length)
                    % model_quality.SYNTHETIC_VOCAB
                }

        def fake_load(model_id, device, precision, revision=None):
            return (
                model_quality.build_synthetic_model(seed=0, device=device),
                FakeTokenizer(),
                "stubbed",
            )

        monkeypatch.setattr(model_quality, "load_model", fake_load)

        report = perplexity_driver.run_windowed(
            perplexity_arguments("--context-length", "8", "--stride", "4")
        )

        assert report.totals["total"] > 0
        assert report.settings["models"][0]["description"] == "stubbed"

    def test_an_unsupported_format_is_skipped_with_its_reason(
        self, monkeypatch
    ):
        from custom_lllm_infereence_engine.engine.quantization.manager import (
            QuantizationManager,
        )

        monkeypatch.setattr(
            QuantizationManager,
            "unsupported_reason",
            lambda self, device: "injected: unsupported",
        )

        report = perplexity_driver.run_windowed(
            perplexity_arguments("--context-length", "8")
        )

        assert report.totals["skipped"] == report.totals["total"]

    def test_a_failing_candidate_is_recorded_not_raised(self, monkeypatch):
        original = model_evaluation.evaluate_corpus_windowed

        calls = {"count": 0}

        def flaky(*arguments, **keywords):
            calls["count"] += 1

            # The first call is the reference; every candidate fails.
            if calls["count"] == 1:
                return original(*arguments, **keywords)

            raise RuntimeError("the candidate forward failed")

        monkeypatch.setattr(
            model_evaluation, "evaluate_corpus_windowed", flaky
        )

        report = perplexity_driver.run_windowed(
            perplexity_arguments("--context-length", "8")
        )

        assert report.totals["skipped"] == report.totals["total"]
        assert "RuntimeError" in report.rows[0]["reason"]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def empty_report(name: str) -> BenchmarkReport:
    return BenchmarkReport(name=name, profile="smoke")


class TestSummaries:

    def test_the_divergence_summary_says_when_nothing_passed(self, capsys):
        divergence_driver.print_summary(empty_report("logits_divergence"), (1,))

        assert "no successful cases" in capsys.readouterr().out

    def test_the_perplexity_summary_says_when_nothing_passed(self, capsys):
        perplexity_driver.print_summary(empty_report("perplexity"))

        assert "no successful cases" in capsys.readouterr().out

    def test_the_windowed_summary_says_when_nothing_passed(self, capsys):
        perplexity_driver.print_windowed_summary(
            empty_report("perplexity_windowed")
        )

        assert "no successful cases" in capsys.readouterr().out

    def test_the_divergence_summary_reports_a_passing_run(self, capsys):
        report = divergence_driver.run(divergence_arguments())

        divergence_driver.print_summary(report, (1, 5))

        output = capsys.readouterr().out

        assert "LOGITS DIVERGENCE" in output
        assert "tied weights preserved" in output

    def test_the_divergence_summary_reports_a_broken_integrity_check(
        self, capsys
    ):
        report = divergence_driver.run(divergence_arguments())

        # A row whose weights were not restored must be called out, because
        # the next format's reference would be the previous format's
        # candidate.
        report.rows[0]["weights_restored"] = False

        divergence_driver.print_summary(report, (1, 5))

        assert "FAILED the integrity check" in capsys.readouterr().out

    def test_the_perplexity_summary_reports_a_broken_integrity_check(
        self, capsys
    ):
        report = perplexity_driver.run(perplexity_arguments())

        report.rows[0]["tied_preserved"] = False

        perplexity_driver.print_summary(report)

        assert "FAILED the integrity check" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

class TestMain:

    def test_the_divergence_command_runs_and_reports(self, capsys, tmp_path):
        report = divergence_driver.main(
            SMALLEST + ["--json", str(tmp_path / "d.json")]
        )

        output = capsys.readouterr().out

        assert report.totals["failed"] == 0
        assert "Q10.11 LOGITS DIVERGENCE" in output
        assert "not native quantized inference" in output
        assert (tmp_path / "d.json").is_file()

    def test_the_perplexity_command_runs_and_reports(self, capsys, tmp_path):
        arguments = [
            item for item in SMALLEST if item not in ("--group-size", "64")
        ]

        report = perplexity_driver.main(
            arguments + ["--csv", str(tmp_path / "p.csv")]
        )

        output = capsys.readouterr().out

        assert report.totals["failed"] == 0
        assert "Q10.12 PERPLEXITY" in output
        assert "not a quality benchmark" in output
        assert (tmp_path / "p.csv").is_file()

    def test_the_perplexity_command_takes_the_windowed_path(self, capsys):
        arguments = [
            item for item in SMALLEST if item not in ("--group-size", "64")
        ]

        perplexity_driver.main(
            arguments + ["--context-length", "8", "--stride", "4"]
        )

        output = capsys.readouterr().out

        assert "sliding windows: context 8, stride 4" in output

    def test_a_failing_case_exits_nonzero(self, monkeypatch, capsys):
        # A benchmark that reports failures must not exit 0: a CI run would
        # otherwise treat a broken matrix as a pass.
        def failing(arguments):
            report = empty_report("logits_divergence")
            report.add_failure(
                RuntimeError("injected failure"), case="int8/group_64"
            )
            return report

        monkeypatch.setattr(divergence_driver, "run", failing)

        with pytest.raises(SystemExit) as exit_code:
            divergence_driver.main(SMALLEST)

        assert exit_code.value.code == 1

    def test_a_failing_perplexity_case_exits_nonzero(self, monkeypatch):
        def failing(arguments):
            report = empty_report("perplexity")
            report.add_failure(
                RuntimeError("injected failure"), case="int8/group_64"
            )
            return report

        monkeypatch.setattr(perplexity_driver, "run", failing)

        with pytest.raises(SystemExit) as exit_code:
            perplexity_driver.main(
                [item for item in SMALLEST if item not in ("--group-size", "64")]
            )

        assert exit_code.value.code == 1
