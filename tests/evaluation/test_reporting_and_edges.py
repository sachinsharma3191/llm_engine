"""The reporting surfaces and the paths the main suites do not reach.

Not coverage padding: each test below asserts something a reader of a report
would rely on — that an overflowed perplexity says so in words, that a
comparison's per-document rows line up, that a summary of an undefined
result does not pretend to a number.
"""

import json
import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    distributions,
    perplexity as pp,
    positions,
    windows,
)
from custom_lllm_infereence_engine.engine.evaluation.logits_divergence import (
    DivergenceMetric,
    LogitsDivergenceAnalyzer,
    LogitsDivergenceConfig,
    summarize_positions,
)
from custom_lllm_infereence_engine.engine.evaluation.perplexity import (
    LogitsAlignment,
    PerplexityAccumulator,
    PerplexityConfig,
    PerplexityEvaluator,
    TokenNLLStatistics,
)
from tests.evaluation.conftest import DEVICE_IDS, DEVICES


class TestPerplexitySummary:

    def test_a_defined_result_reports_every_headline(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.full((10,), 1.5, dtype=torch.float64))

        text = accumulator.finalize(
            500, "torch.float64", "cpu"
        ).summary()

        for expected in (
            "valid targets",
            "mean NLL",
            "perplexity",
            "bits per token",
            "geometric mean P",
            "arithmetic mean P",
        ):
            assert expected in text

    def test_an_overflowed_perplexity_says_so_in_words(self):
        """A reader must not see a blank where a catastrophe belongs."""

        accumulator = PerplexityAccumulator()

        accumulator.update(torch.full((4,), 800.0, dtype=torch.float64))

        result = accumulator.finalize(500, "torch.float64", "cpu")

        assert result.overflowed is True
        assert "infinite" in result.summary()
        assert "mean NLL        : 800.000000" in result.summary()

    def test_an_undefined_result_does_not_invent_a_number(self):
        text = PerplexityAccumulator().finalize(
            500, "torch.float32", "cpu"
        ).summary()

        assert text.startswith("undefined")

    def test_the_ranking_line_appears_only_when_computed(self):
        generator = torch.Generator().manual_seed(91)

        logits = torch.randn(1, 5, 32, generator=generator)
        ids = torch.randint(0, 32, (1, 5), generator=generator)

        without = PerplexityEvaluator().evaluate(
            logits, LogitsAlignment.CAUSAL, input_ids=ids
        )

        with_ranking = PerplexityEvaluator(
            PerplexityConfig(compute_target_ranking=True)
        ).evaluate(logits, LogitsAlignment.CAUSAL, input_ids=ids)

        assert "target top-1" not in without.summary()
        assert "target top-1" in with_ranking.summary()

    def test_the_aggregation_note_names_the_macro_average(self):
        result = PerplexityAccumulator().finalize(
            500, "torch.float32", "cpu"
        )

        assert "macro average" in result.aggregation_note

    def test_the_serialized_form_carries_a_status_for_every_special(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.full((4,), 800.0, dtype=torch.float64))

        described = accumulator.finalize(
            500, "torch.float64", "cpu"
        ).as_dict()

        assert described["perplexity"] is None
        assert described["perplexity_status"] == "positive_infinity"

        json.dumps(described, allow_nan=False)


class TestNumberStatus:

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1.0, "finite"),
            (None, "undefined"),
            (float("inf"), "positive_infinity"),
            (float("-inf"), "negative_infinity"),
            (float("nan"), "nan"),
        ],
    )
    def test_every_status(self, value, expected):
        assert pp._number_status(value) == expected

    @pytest.mark.parametrize(
        "value", [float("inf"), float("-inf"), float("nan"), None]
    )
    def test_non_finite_values_become_null(self, value):
        assert pp._json_number(value) is None

    def test_a_finite_value_passes_through(self):
        assert pp._json_number(2.5) == 2.5

    def test_a_nan_mean_gives_a_nan_perplexity(self):
        assert math.isnan(pp.perplexity_of(float("nan")))


class TestTokenStatistics:

    def test_an_empty_input_gives_an_empty_summary(self):
        found = TokenNLLStatistics.of(None)

        assert found.count == 0
        assert found.mean is None

    def test_an_empty_tensor_gives_an_empty_summary(self):
        found = TokenNLLStatistics.of(torch.zeros(0))

        assert found.count == 0

    def test_percentiles_are_observed_values(self):
        """Nearest-rank, so every reported figure is a real sample."""

        found = TokenNLLStatistics.of(
            torch.arange(10, dtype=torch.float64)
        )

        for value in (
            found.median,
            found.p95,
            found.p99,
            found.minimum,
            found.maximum,
        ):
            assert value == int(value)


class TestDivergencePositionSummary:

    def test_an_absent_metric_summarizes_as_empty(self):
        found = summarize_positions("missing", None)

        assert found.is_empty is True
        assert found.mean is None

    def test_an_all_undefined_metric_reports_its_count(self):
        found = summarize_positions(
            "cosine", torch.tensor([float("nan"), float("nan")])
        )

        assert found.count == 0
        assert found.undefined_count == 2

    def test_a_partially_defined_metric_summarizes_the_rest(self):
        found = summarize_positions(
            "cosine", torch.tensor([1.0, float("nan"), 3.0])
        )

        assert found.count == 2
        assert found.mean == pytest.approx(2.0)
        assert found.undefined_count == 1

    def test_undefined_cosine_positions_are_counted_not_substituted(self):
        """A zero-norm position has no cosine; reporting 0 or 1 would be a
        claim about direction that cannot be made."""

        reference = torch.tensor([[[1.0, 2.0]], [[0.0, 0.0]]])
        candidate = torch.tensor([[[1.0, 2.0]], [[1.0, 1.0]]])

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(reference, candidate)

        assert result.cosine_undefined_positions == 1
        assert result.per_position["cosine_similarity"].count == 1

    def test_infinite_relative_l2_positions_are_counted(self):
        reference = torch.tensor([[[1.0, 2.0]], [[0.0, 0.0]]])
        candidate = torch.tensor([[[1.0, 2.0]], [[1.0, 1.0]]])

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(reference, candidate)

        assert result.relative_l2_infinite_positions == 1


class TestSelectiveMetrics:

    def test_requesting_one_metric_leaves_the_others_absent(self):
        config = LogitsDivergenceConfig(
            metrics={DivergenceMetric.MAE}, top_k=(1,)
        )

        result = LogitsDivergenceAnalyzer(config).analyze(
            torch.randn(1, 4, 16), torch.randn(1, 4, 16)
        )

        assert result.global_mae is not None
        assert result.global_rmse is None
        assert result.forward_kl_mean is None
        assert result.top1_agreement is None
        assert result.topk_overlap == {}

    def test_only_divergences(self):
        config = LogitsDivergenceConfig(
            metrics={DivergenceMetric.FORWARD_KL}, top_k=(1,)
        )

        result = LogitsDivergenceAnalyzer(config).analyze(
            torch.randn(1, 4, 16), torch.randn(1, 4, 16)
        )

        assert result.forward_kl_mean is not None
        assert result.reverse_kl_mean is None
        assert result.global_mae is None

    def test_only_ranking(self):
        config = LogitsDivergenceConfig(
            metrics={DivergenceMetric.TOPK_OVERLAP}, top_k=(2,)
        )

        result = LogitsDivergenceAnalyzer(config).analyze(
            torch.randn(1, 4, 16), torch.randn(1, 4, 16)
        )

        assert result.topk_overlap[2] is not None
        assert result.top1_agreement is None

    def test_the_config_round_trips_through_its_dictionary(self):
        config = LogitsDivergenceConfig(
            top_k=(1, 3),
            chunk_size=8,
            metric_dtype=torch.float64,
            accumulation_dtype=torch.float64,
        )

        described = config.as_dict()

        assert described["top_k"] == [1, 3]
        assert described["metric_dtype"] == "torch.float64"
        assert described["accumulation_dtype"] == "torch.float64"

    def test_duplicate_top_k_values_are_collapsed(self):
        assert LogitsDivergenceConfig(top_k=(5, 1, 5)).top_k == (1, 5)


class TestComparisonGroups:

    def test_per_document_rows_are_paired(self):
        reference = _grouped_result({"a": (10, 1.0), "b": (10, 2.0)})
        candidate = _grouped_result({"a": (10, 1.5), "b": (10, 2.0)})

        comparison = pp.compare(reference, candidate)

        rows = {row["document"]: row for row in comparison.per_document}

        assert rows["a"]["delta_mean_nll"] == pytest.approx(0.5)
        assert rows["b"]["delta_mean_nll"] == pytest.approx(0.0)
        assert rows["a"]["ratio"] == pytest.approx(math.exp(0.5))

    def test_a_document_missing_from_the_candidate_is_dropped(self):
        reference = _grouped_result({"a": (10, 1.0), "b": (10, 2.0)})
        candidate = _grouped_result({"a": (10, 1.0)})

        comparison = pp.compare(reference, candidate)

        assert [row["document"] for row in comparison.per_document] == ["a"]

    def test_per_category_rows_are_paired(self):
        reference = _grouped_result(
            {"x": (10, 1.0)}, label="category"
        )
        candidate = _grouped_result(
            {"x": (10, 3.0)}, label="category"
        )

        comparison = pp.compare(reference, candidate)

        assert comparison.per_category[0]["delta_mean_nll"] == (
            pytest.approx(2.0)
        )

    def test_target_accuracy_change_is_reported_when_both_have_it(self):
        reference = _grouped_result({"a": (10, 1.0)})
        candidate = _grouped_result({"a": (10, 1.0)})

        object.__setattr__(reference, "target_top1_accuracy", 0.5)
        object.__setattr__(candidate, "target_top1_accuracy", 0.4)

        comparison = pp.compare(reference, candidate)

        assert comparison.target_accuracy_change == pytest.approx(-0.1)


def _grouped_result(groups: dict, label: str = "document"):

    accumulator = PerplexityAccumulator()

    for name, (count, nll) in groups.items():

        payload = torch.full((count,), nll, dtype=torch.float64)

        if label == "document":
            accumulator.update(payload, document=name)
        else:
            accumulator.update(payload, category=name)

    return accumulator.finalize(500, "torch.float64", "cpu")


class TestEvaluatorPaths:

    def test_documents_and_categories_reach_the_result(self):
        generator = torch.Generator().manual_seed(92)

        result = PerplexityEvaluator().evaluate(
            torch.randn(1, 6, 32, generator=generator),
            LogitsAlignment.CAUSAL,
            input_ids=torch.randint(0, 32, (1, 6), generator=generator),
            document="doc-1",
            category="prose",
        )

        assert result.per_document[0]["document"] == "doc-1"
        assert result.per_category[0]["category"] == "prose"

    def test_the_aligned_path_scores_every_position(self):
        generator = torch.Generator().manual_seed(93)

        result = PerplexityEvaluator().evaluate(
            torch.randn(1, 5, 32, generator=generator),
            LogitsAlignment.ALIGNED,
            targets=torch.randint(0, 32, (1, 5), generator=generator),
        )

        assert result.valid_tokens == 5

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_accumulation_dtype_follows_the_device(self, device):
        generator = torch.Generator().manual_seed(94)

        result = PerplexityEvaluator().evaluate(
            torch.randn(1, 4, 32, generator=generator).to(device),
            LogitsAlignment.CAUSAL,
            input_ids=torch.randint(
                0, 32, (1, 4), generator=generator
            ).to(device),
        )

        expected = (
            "torch.float64"
            if distributions.device_supports_float64(device)
            else "torch.float32"
        )

        assert result.accumulation_dtype == expected

    def test_float64_accumulation_is_refused_without_the_dtype(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs a device without float64")

        with pytest.raises(ValueError, match="no float64"):
            PerplexityEvaluator(
                PerplexityConfig(accumulation_dtype=torch.float64)
            ).evaluate(
                torch.randn(1, 3, 16, device="mps"),
                LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(
                    1, 3, dtype=torch.long, device="mps"
                ),
            )

    def test_a_one_dimensional_logits_vector_with_an_aligned_target(self):
        result = PerplexityEvaluator().evaluate(
            torch.zeros(10),
            LogitsAlignment.ALIGNED,
            targets=torch.tensor([3]),
        )

        assert result.valid_tokens == 1
        assert result.mean_nll == pytest.approx(math.log(10), abs=1e-6)

    def test_an_empty_ranking_update_is_a_no_op(self):
        accumulator = PerplexityAccumulator()

        accumulator.update_ranking(
            torch.zeros(0, 10), torch.zeros(0, dtype=torch.long)
        )

        assert accumulator.ranking_positions == 0

    def test_an_empty_update_is_a_no_op(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.zeros(0))

        assert accumulator.total_tokens == 0


class TestDistributionHelpers:

    def test_softmax_rows_sum_to_one(self):
        found = distributions.softmax(
            torch.randn(4, 32), torch.float64
        ).sum(dim=-1)

        assert torch.allclose(found, torch.ones_like(found), atol=1e-12)

    def test_log_sum_exp_accepts_an_explicit_dtype(self):
        found = distributions.log_sum_exp(
            torch.zeros(1, 8, dtype=torch.float32), torch.float64
        )

        assert found.dtype is torch.float64

    def test_is_normalized_flags_a_bad_row(self):
        found = distributions.is_normalized(
            torch.tensor([[0.5, 0.5], [0.5, 0.1]])
        )

        assert found.tolist() == [True, False]

    def test_log_probabilities_accepts_an_explicit_dtype(self):
        found = distributions.log_probabilities_from(
            torch.tensor([[0.25, 0.75]]),
            are_logits=False,
            dtype=torch.float64,
        )

        assert found.dtype is torch.float64

    def test_the_resolution_dictionary_is_json_shaped(self):
        described = distributions.resolve_metric_dtype(
            torch.zeros(4, dtype=torch.float16)
        ).as_dict()

        json.dumps(described)

        assert described["policy"] == "promoted"
        assert "promoted" in described["note"]

    def test_the_float64_note_explains_what_it_buys(self):
        described = distributions.resolve_metric_dtype(
            torch.zeros(4, dtype=torch.float64), torch.float64
        ).as_dict()

        assert "headroom" in described["note"]


class TestWindowEdges:

    def test_a_window_knows_its_scored_indices(self):
        plan = windows.build_plan([10], context_length=8, stride=4)

        assert list(plan.windows[0].scored_indices) == list(range(1, 8))

    def test_the_window_dictionary_is_complete(self):
        described = windows.build_plan(
            [10], context_length=8, stride=4
        ).windows[0].as_dict()

        for key in (
            "document",
            "input_start",
            "input_end",
            "score_start",
            "score_end",
            "scored_count",
            "context_only_count",
        ):
            assert key in described

    def test_a_target_mask_can_be_built_on_a_device(self):
        plan = windows.build_plan([10], context_length=8, stride=4)

        mask = windows.target_mask_for(
            plan.windows[0], device=torch.device("cpu")
        )

        assert mask.device.type == "cpu"

    def test_the_missing_sample_names_the_unscored_targets(self):
        plan = windows.build_plan([20], context_length=8, stride=8)

        verification = plan.verify()

        assert verification["missing_sample"][0]
