"""The refusals, the undefined results and the paths nothing ordinary takes.

Separated from the mathematical tests because the subject is different:
nothing here checks a number against a closed form. These assert that a
malformed call is refused with a message that names the mistake, that an
evaluation with nothing in it reports *undefined* rather than zero, and that
the branches an ordinary run never reaches behave when they are reached.

A metric that silently returns 0.0 for an empty evaluation is worse than one
that returns nothing, because 0.0 is also what a perfect candidate scores.
"""

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    corpus as corpus_module,
    distributions,
    logits_divergence as ld,
    model_evaluation as me,
    perplexity as px,
    positions,
    windows,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    model_quality,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)

CPU = torch.device("cpu")


def small_config(**overrides) -> ld.LogitsDivergenceConfig:
    """A config whose top-K values fit a toy vocabulary.

    The default top_k reaches 50, which a vocabulary of 4 or 8 cannot
    support — and is refused, correctly, before anything else is checked.
    """

    arguments = {"top_k": (1, 2)}
    arguments.update(overrides)

    return ld.LogitsDivergenceConfig(**arguments)


def undefined_result() -> ld.LogitsDivergenceResult:
    """A result for an evaluation that scored nothing.

    Built directly because the analyzer refuses an all-masked input rather
    than producing this. The result type is public, a future caller can
    assemble one, and its summary must say *undefined* rather than print
    zeros that read as a perfect candidate.
    """

    return ld.LogitsDivergenceResult(
        evaluated_positions=0,
        excluded_positions=4,
        total_positions=4,
        vocabulary_size=8,
        batch_size=1,
        sequence_length=4,
        position_selection="all_valid",
        input_dtype="torch.float32",
        metric_dtype="torch.float32",
        accumulation_dtype="torch.float64",
        dtype_policy="as_provided",
        device="cpu",
        global_mae=None,
        max_absolute_error=None,
        global_rmse=None,
        global_relative_l2=None,
        global_cosine_similarity=None,
        forward_kl_mean=None,
        reverse_kl_mean=None,
        jensen_shannon_mean=None,
        jensen_shannon_distance=None,
        top1_agreement=None,
        top1_matching_positions=0,
        top1_mismatching_positions=0,
        reference_top1_confidence_mean=None,
        candidate_top1_confidence_mean=None,
        candidate_at_reference_top1_mean=None,
        reference_top1_margin_mean=None,
        topk_overlap={},
        per_position={},
        per_sequence=[],
        cosine_undefined_positions=0,
        relative_l2_infinite_positions=0,
        roundoff_clamped_positions=0,
        worst_negative_divergence=0.0,
        jensen_shannon_bound_violations=0,
        config={},
    )


# ---------------------------------------------------------------------------
# positions: the shape and device guards
# ---------------------------------------------------------------------------

class TestPositionGuards:

    def test_logits_must_be_a_tensor(self):
        with pytest.raises(TypeError, match="must be a torch.Tensor"):
            positions.normalize_logits([[1.0, 2.0]])

    def test_the_type_error_names_the_argument(self):
        with pytest.raises(TypeError, match="reference_logits"):
            positions.normalize_logits(None, name="reference_logits")

    def test_a_mask_must_be_a_tensor(self):
        with pytest.raises(TypeError, match="must be a torch.Tensor"):
            positions.validate_mask(
                [1, 1, 0],
                batch_size=1,
                sequence_length=3,
                device=CPU,
                name="attention_mask",
            )

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs a second device"
    )
    def test_a_mask_on_another_device_is_refused_not_moved(self):
        mask = torch.ones(1, 4, dtype=torch.bool, device="mps")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            positions.validate_mask(
                mask,
                batch_size=1,
                sequence_length=4,
                device=CPU,
                name="attention_mask",
            )

    def test_a_mask_of_unsupported_dtype_is_refused(self):
        mask = torch.ones(1, 4, dtype=torch.complex64)

        with pytest.raises(ValueError, match="unsupported dtype"):
            positions.validate_mask(
                mask,
                batch_size=1,
                sequence_length=4,
                device=CPU,
                name="attention_mask",
            )

    def test_a_one_dimensional_mask_is_treated_as_one_sequence(self):
        shaped = positions.validate_mask(
            torch.tensor([1, 1, 0, 0]),
            batch_size=1,
            sequence_length=4,
            device=CPU,
            name="attention_mask",
        )

        assert shaped.shape == (1, 4)
        assert shaped.dtype is torch.bool
        assert shaped.tolist() == [[True, True, False, False]]

    def test_last_valid_index_needs_a_two_dimensional_mask(self):
        with pytest.raises(ValueError, match=r"\[batch, sequence\]"):
            positions.last_valid_index(torch.ones(4, dtype=torch.bool))

    def test_a_negative_chunk_count_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            list(positions.chunk_slices(-1, 8))


# ---------------------------------------------------------------------------
# distributions: the notes and the explicit-dtype paths
# ---------------------------------------------------------------------------

class TestDistributionNotes:

    def test_a_float32_input_reports_its_own_dtype(self):
        resolution = distributions.resolve_metric_dtype(
            torch.zeros(4), None
        )

        assert resolution.policy is distributions.DtypePolicy.AS_PROVIDED
        assert "the input's own" in resolution.note

    def test_the_note_survives_the_dictionary_form(self):
        described = distributions.resolve_metric_dtype(
            torch.zeros(4), None
        ).as_dict()

        assert described["policy"] == "as_provided"
        assert "torch.float32" in described["note"]

    def test_softmax_honours_an_explicit_dtype(self):
        probabilities = distributions.softmax(
            torch.zeros(1, 4, dtype=torch.float16), dtype=torch.float32
        )

        assert probabilities.dtype is torch.float32
        assert probabilities.sum().item() == pytest.approx(1.0)

    def test_softmax_without_a_dtype_keeps_the_input_dtype(self):
        probabilities = distributions.softmax(
            torch.zeros(1, 4, dtype=torch.float16)
        )

        assert probabilities.dtype is torch.float16


# ---------------------------------------------------------------------------
# windows: the parameter guards and the exhausted-document path
# ---------------------------------------------------------------------------

class TestWindowGuards:

    @pytest.mark.parametrize("stride", [1.5, "4", None, True])
    def test_a_non_integer_stride_is_refused(self, stride):
        with pytest.raises(ValueError, match="stride must be an integer"):
            windows.validate_window_parameters(8, stride)

    def test_a_plan_over_a_short_document_has_one_window(self):
        plan = windows.build_plan([5], context_length=8, stride=4)

        assert plan.window_count == 1
        assert plan.verify()["missing_eligible_targets"] == 0

    def test_the_final_window_is_not_repeated(self):
        # A stride that would re-enter a document already scored to its end
        # must stop rather than emit a window with nothing new in it.
        plan = windows.build_plan([9], context_length=8, stride=4)

        assert all(window.scored_count > 0 for window in plan.windows)

        report = plan.verify()
        assert report["duplicate_scores"] == 0
        assert report["missing_eligible_targets"] == 0
        assert report["complete_and_unique"] is True

    def test_a_window_with_nothing_new_to_score_is_dropped(self):
        # Three tokens, context 2, stride 2: the second window holds only
        # the final token, whose target lies outside it. A forward pass for
        # it would compute logits that nothing is scored against.
        plan = windows.build_plan([3], context_length=2, stride=2)

        assert plan.window_count == 1
        assert plan.windows[0].input_end == 2

        report = plan.verify()

        # The third token's target is genuinely lost, which is the
        # documented cost of non-overlapping windows, counted rather than
        # hidden.
        assert report["missing_eligible_targets"] == 1
        assert report["duplicate_scores"] == 0

    def test_a_stride_of_one_terminates_and_scores_everything(self):
        plan = windows.build_plan([20], context_length=4, stride=1)

        report = plan.verify()

        assert report["missing_eligible_targets"] == 0
        assert report["duplicate_scores"] == 0
        assert report["scored_targets"] == 19

    def test_a_duplicate_is_counted_rather_than_hidden(self):
        # Two windows built by hand over the same targets: verify() exists to
        # catch exactly this, so it is tested against it directly.
        window = windows.Window(
            document=0,
            input_start=0,
            input_end=8,
            score_start=1,
            score_end=8,
        )
        plan = windows.WindowPlan(
            windows=(window, window),
            document_lengths=(8,),
            context_length=8,
            stride=8,
            mode=windows.WindowMode.NON_OVERLAPPING,
            boundary_policy=windows.BoundaryPolicy.INDEPENDENT,
        )

        report = plan.verify()

        assert report["duplicate_scores"] == 7
        assert report["complete_and_unique"] is False


# ---------------------------------------------------------------------------
# logits divergence: an evaluation with nothing in it
# ---------------------------------------------------------------------------

def empty_accumulator() -> ld.LogitsDivergenceAccumulator:
    return ld.LogitsDivergenceAccumulator(
        config=ld.LogitsDivergenceConfig(),
        device=CPU,
        accumulation_dtype=torch.float64,
        batch_size=1,
        vocabulary_size=8,
    )


class TestEmptyDivergence:

    def test_an_empty_update_changes_nothing(self):
        accumulator = empty_accumulator()

        accumulator.update(
            torch.zeros(0, 8),
            torch.zeros(0, 8),
            torch.zeros(0, dtype=torch.long),
        )

        assert accumulator.element_count == 0
        assert accumulator.position_count == 0

    @pytest.mark.parametrize(
        "name",
        [
            "global_mae",
            "global_rmse",
            "global_relative_l2",
            "global_cosine",
            "top1_agreement",
        ],
    )
    def test_every_global_metric_is_undefined_not_zero(self, name):
        # 0.0 is what a perfect candidate scores. An evaluation that scored
        # nothing must not be reported the same way.
        assert getattr(empty_accumulator(), name) is None

    def test_the_mean_divergences_are_undefined_too(self):
        accumulator = empty_accumulator()

        for total in (
            accumulator.forward_kl_sum,
            accumulator.reverse_kl_sum,
            accumulator.jensen_shannon_sum,
        ):
            assert accumulator._mean(total) is None

    def test_a_fully_masked_analysis_is_refused(self):
        reference = torch.randn(
            1, 4, 8, generator=torch.Generator().manual_seed(3)
        )

        # Returning a result of all zeros here would read as a perfect
        # candidate, so the analyzer refuses instead.
        with pytest.raises(ValueError, match="every position is masked out"):
            ld.LogitsDivergenceAnalyzer(small_config()).analyze(
                reference,
                reference.clone(),
                attention_mask=torch.zeros(1, 4, dtype=torch.bool),
            )

    def test_an_undefined_cosine_is_rendered_as_undefined(self):
        # Two all-zero logits tensors: the norms are zero, so the cosine
        # similarity has no value and must not be printed as 0 or 1.
        result = ld.LogitsDivergenceAnalyzer(small_config()).analyze(
            torch.zeros(1, 3, 8), torch.zeros(1, 3, 8)
        )

        assert result.global_cosine_similarity is None
        assert result.cosine_undefined_positions == 3
        assert "logits cosine (global): undefined" in result.summary()

    def test_a_result_that_evaluated_nothing_summarises_as_undefined(self):
        summary = undefined_result().summary()

        assert "undefined" in summary
        assert "top-1 agreement" not in summary


class TestDivergenceDtypeGuards:

    def test_an_unsupported_accumulation_dtype_is_refused(self):
        analyzer = ld.LogitsDivergenceAnalyzer(
            small_config(accumulation_dtype=torch.float16)
        )

        with pytest.raises(ValueError, match="is not supported"):
            analyzer.analyze(torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))

    def test_float64_accumulation_is_honoured_where_it_exists(self):
        analyzer = ld.LogitsDivergenceAnalyzer(
            small_config(accumulation_dtype=torch.float64)
        )

        result = analyzer.analyze(torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))

        assert result.accumulation_dtype == "torch.float64"

    def test_float32_accumulation_is_honoured_when_asked_for(self):
        analyzer = ld.LogitsDivergenceAnalyzer(
            small_config(accumulation_dtype=torch.float32)
        )

        result = analyzer.analyze(torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))

        assert result.accumulation_dtype == "torch.float32"

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs MPS"
    )
    def test_float64_accumulation_on_mps_is_refused_not_downgraded(self):
        analyzer = ld.LogitsDivergenceAnalyzer(
            small_config(accumulation_dtype=torch.float64)
        )

        with pytest.raises(ValueError, match="no float64"):
            analyzer.analyze(
                torch.zeros(1, 2, 4, device="mps"),
                torch.zeros(1, 2, 4, device="mps"),
            )


class TestMetricSelection:

    def test_reverse_kl_alone_does_not_compute_forward_kl(self):
        config = small_config(
            metrics=frozenset({ld.DivergenceMetric.REVERSE_KL}),
        )

        result = ld.LogitsDivergenceAnalyzer(config).analyze(
            torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(4)),
            torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(5)),
        )

        assert result.reverse_kl_mean is not None
        assert result.forward_kl_mean is None

    def test_top1_alone_does_not_compute_top_k_overlap(self):
        config = small_config(
            metrics=frozenset({ld.DivergenceMetric.TOP1_AGREEMENT}),
        )

        result = ld.LogitsDivergenceAnalyzer(config).analyze(
            torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(6)),
            torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(7)),
        )

        assert result.top1_agreement is not None
        assert result.topk_overlap == {}


# ---------------------------------------------------------------------------
# perplexity: the token-tensor guards
# ---------------------------------------------------------------------------

class TestTokenGuards:

    def test_input_ids_must_be_a_tensor(self):
        with pytest.raises(TypeError, match="must be a torch.Tensor"):
            px.prepare_targets(
                torch.zeros(1, 4, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=[[1, 2, 3, 4]],
            )

    def test_too_many_dimensions_are_refused(self):
        with pytest.raises(ValueError, match="dimensions"):
            px.prepare_targets(
                torch.zeros(1, 4, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 1, 4, dtype=torch.long),
            )

    def test_a_shape_the_logits_contradict_is_refused(self):
        with pytest.raises(ValueError, match="but the logits imply"):
            px.prepare_targets(
                torch.zeros(1, 4, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 6, dtype=torch.long),
            )

    def test_a_single_token_sequence_is_refused_for_causal_scoring(self):
        with pytest.raises(ValueError, match="no next token to predict"):
            px.prepare_targets(
                torch.zeros(1, 1, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 1, dtype=torch.long),
            )

    def test_no_targets_means_nothing_to_range_check(self):
        # Called directly: every public route to it is refused earlier, and
        # the guard is what keeps min()/max() off an empty tensor should a
        # future caller reach it with nothing to score.
        px._validate_target_ids(torch.zeros(0, dtype=torch.long), 8)

    def test_an_out_of_range_target_is_refused(self):
        with pytest.raises(ValueError, match="outside the vocabulary"):
            px.prepare_targets(
                torch.zeros(1, 4, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=torch.full((1, 4), 999, dtype=torch.long),
            )

    def test_the_range_check_precedes_masking(self):
        # Deliberate: an id outside the vocabulary is refused even where it
        # is masked out, because it means the ids and the logits came from
        # different tokenizers, which no mask makes safe.
        with pytest.raises(ValueError, match="outside the vocabulary"):
            px.prepare_targets(
                torch.zeros(1, 4, 8),
                px.LogitsAlignment.CAUSAL,
                input_ids=torch.full((1, 4), 999, dtype=torch.long),
                attention_mask=torch.zeros(1, 4, dtype=torch.bool),
            )

    def test_the_alignment_describes_itself_as_data(self):
        described = px.prepare_targets(
            torch.zeros(1, 4, 8),
            px.LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 4, dtype=torch.long),
        ).as_dict()

        assert described["alignment"] == "causal"
        assert described["valid_targets"] == 3
        assert described["structurally_unscorable"] == 1
        assert "last logit" in described["note"]


class TestPerplexityConfigGuards:

    def test_a_non_integer_top_k_is_refused(self):
        with pytest.raises(ValueError, match="must be integers"):
            px.PerplexityConfig(target_top_k=(1, 5.0))

    def test_a_boolean_top_k_is_refused(self):
        with pytest.raises(ValueError, match="must be integers"):
            px.PerplexityConfig(target_top_k=(True,))

    def test_a_top_k_below_one_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            px.PerplexityConfig(target_top_k=(0,))


class TestPerplexityDtypeGuards:

    def test_float64_metrics_are_honoured_where_they_exist(self):
        evaluator = px.PerplexityEvaluator(
            px.PerplexityConfig(metric_dtype=torch.float64)
        )

        result = evaluator.evaluate(
            torch.zeros(1, 4, 8, dtype=torch.float64),
            px.LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 4, dtype=torch.long),
        )

        assert result.accumulation_dtype == "torch.float64"

    def test_float32_metrics_are_honoured_when_asked_for(self):
        evaluator = px.PerplexityEvaluator(
            px.PerplexityConfig(accumulation_dtype=torch.float32)
        )

        result = evaluator.evaluate(
            torch.zeros(1, 4, 8),
            px.LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 4, dtype=torch.long),
        )

        assert result.accumulation_dtype == "torch.float32"


# ---------------------------------------------------------------------------
# perplexity: accumulation and comparison edges
# ---------------------------------------------------------------------------

def filled(losses, **labels) -> px.PerplexityAccumulator:
    accumulator = px.PerplexityAccumulator()
    accumulator.update(torch.tensor(losses, dtype=torch.float64), **labels)
    return accumulator


class TestAccumulatorMerging:

    def test_merging_brings_in_groups_the_target_never_saw(self):
        first = filled([1.0, 1.0], document="a", category="prose")
        second = filled([3.0], document="b", category="code")

        first.merge(second)

        documents = {row["document"] for row in first._grouped(
            first._by_document, "document"
        )}
        categories = {row["category"] for row in first._grouped(
            first._by_category, "category"
        )}

        assert documents == {"a", "b"}
        assert categories == {"prose", "code"}

    def test_merging_sums_a_group_both_sides_have(self):
        first = filled([1.0, 1.0], document="a")
        second = filled([3.0], document="a")

        first.merge(second)

        row = first._grouped(first._by_document, "document")[0]

        # (1 + 1 + 3) / 3, not the mean of the two means.
        assert row["mean_nll"] == pytest.approx(5.0 / 3.0)

    def test_merging_brings_in_sequences_the_target_never_saw(self):
        first = px.PerplexityAccumulator()
        first.update(
            torch.tensor([1.0, 1.0], dtype=torch.float64),
            sequence_index=torch.tensor([0, 0]),
        )

        second = px.PerplexityAccumulator()
        second.update(
            torch.tensor([3.0], dtype=torch.float64),
            sequence_index=torch.tensor([1]),
        )

        first.merge(second)

        assert {
            row["sequence"]
            for row in first._grouped(first._by_sequence, "sequence")
        } == {0, 1}

    def test_the_macro_average_is_undefined_with_no_documents(self):
        assert (
            px.PerplexityAccumulator().macro_average_document_perplexity
            is None
        )

    def test_the_macro_average_is_the_mean_of_document_perplexities(self):
        accumulator = filled([0.0, 0.0], document="a")
        accumulator.update(
            torch.tensor([math.log(4.0)], dtype=torch.float64), document="b"
        )

        # Document a scores 1, document b scores 4.
        assert (
            accumulator.macro_average_document_perplexity
            == pytest.approx(2.5)
        )


def empty_result() -> px.PerplexityResult:
    return px.PerplexityAccumulator().finalize(100, "torch.float32", "cpu")


class TestComparisonEdges:

    def test_two_empty_evaluations_are_not_comparable(self):
        comparison = px.compare(empty_result(), empty_result())

        assert comparison.comparable is False
        assert "Neither evaluation scored any tokens" in comparison.note
        assert comparison.delta_mean_nll is None

    def test_a_result_without_an_arithmetic_mean_omits_the_line(self):
        # ``finalize`` always sets it, so this is the shape a result
        # reconstructed from a stored report can have: the field is
        # optional, and the summary must not format None.
        result = dataclasses.replace(
            filled([1.0, 2.0]).finalize(100, "torch.float32", "cpu"),
            arithmetic_mean_probability=None,
        )

        summary = result.summary()

        assert "arithmetic mean P" not in summary
        assert "mean NLL" in summary

    def test_an_empty_evaluation_summarises_as_undefined(self):
        summary = empty_result().summary()

        assert "undefined" in summary
        assert "arithmetic mean P" not in summary

    def test_an_undefined_comparison_has_no_direction(self):
        assert px.compare(empty_result(), empty_result()).direction == (
            "undefined"
        )

    def test_differing_vocabularies_are_not_comparable(self):
        reference = filled([1.0]).finalize(100, "torch.float32", "cpu")
        candidate = filled([1.0]).finalize(200, "torch.float32", "cpu")

        comparison = px.compare(reference, candidate)

        assert comparison.comparable is False
        assert "vocabularies differ" in comparison.note

    def test_an_unchanged_candidate_is_reported_as_unchanged(self):
        reference = filled([1.0, 2.0]).finalize(100, "torch.float32", "cpu")
        candidate = filled([1.0, 2.0]).finalize(100, "torch.float32", "cpu")

        assert px.compare(reference, candidate).direction == "unchanged"

    def test_a_group_without_a_mean_is_skipped_rather_than_guessed(self):
        rows = px._compare_groups(
            [{"document": "a", "mean_nll": None, "perplexity": None}],
            [{"document": "a", "mean_nll": 1.0, "perplexity": math.e}],
            "document",
        )

        assert rows == []

    def test_a_group_absent_from_the_candidate_is_skipped(self):
        rows = px._compare_groups(
            [{"document": "a", "mean_nll": 1.0, "perplexity": math.e}],
            [{"document": "b", "mean_nll": 1.0, "perplexity": math.e}],
            "document",
        )

        assert rows == []


class TestDiagnosticSummary:

    def test_the_summary_quotes_the_arithmetic_mean_when_present(self):
        evaluator = px.PerplexityEvaluator()

        result = evaluator.evaluate(
            torch.zeros(1, 5, 8),
            px.LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 5, dtype=torch.long),
        )

        summary = result.summary()

        # Uniform logits over 8 tokens: every target has probability 1/8,
        # so both means are 0.125 and perplexity is 8.
        assert result.arithmetic_mean_probability == pytest.approx(0.125)
        assert "arithmetic mean P" in summary
        assert "8" in summary


# ---------------------------------------------------------------------------
# model evaluation: the adapter's own guards
# ---------------------------------------------------------------------------

class ReturnsTuple(torch.nn.Module):

    def forward(self, input_ids):
        return (torch.zeros(*input_ids.shape, 4),)


class ReturnsNothingUseful(torch.nn.Module):

    def forward(self, input_ids):
        return ("not a tensor",)


class PositionalOnly(torch.nn.Module):
    """A plain module that does not accept attention_mask."""

    def forward(self, input_ids):
        return torch.zeros(*input_ids.shape, 4)


class TestAdapterGuards:

    def test_logits_are_taken_from_a_tuple(self):
        output = ReturnsTuple()(torch.zeros(1, 3, dtype=torch.long))

        assert me.extract_logits(output).shape == (1, 3, 4)

    def test_a_tuple_without_a_tensor_is_refused(self):
        output = ReturnsNothingUseful()(torch.zeros(1, 3, dtype=torch.long))

        with pytest.raises(TypeError, match="Could not find logits"):
            me.extract_logits(output)

    def test_an_empty_tuple_is_refused(self):
        with pytest.raises(TypeError, match="Could not find logits"):
            me.extract_logits(())

    def test_a_module_taking_positional_ids_only_still_runs(self):
        inputs = me.EvaluationInputs(
            input_ids=torch.zeros(1, 3, dtype=torch.long),
            attention_mask=torch.ones(1, 3, dtype=torch.long),
        )

        assert me.forward_logits(PositionalOnly(), inputs).shape == (1, 3, 4)

    def test_inputs_without_a_mask_pass_none_through(self):
        inputs = me.EvaluationInputs(
            input_ids=torch.zeros(1, 3, dtype=torch.long),
            attention_mask=None,
        )

        assert me.forward_logits(PositionalOnly(), inputs).shape == (1, 3, 4)

    def test_a_name_torch_knows_but_the_engine_does_not_is_refused(self):
        # "meta" parses as a torch device and is not one this engine runs
        # on, which is the case the ValueError exists for.
        with pytest.raises(ValueError, match="Unknown device"):
            me.resolve_device("meta")

    def test_a_name_torch_rejects_raises_from_torch(self):
        with pytest.raises(RuntimeError):
            me.resolve_device("tpu")

    def test_a_known_device_name_resolves(self):
        assert me.resolve_device("cpu") == CPU


class TestRestoration:

    def test_restoration_can_be_left_unverified(self):
        model = model_quality.build_synthetic_model(seed=0)
        manager = QuantizationManager(
            "int8",
            QuantizationConfig(
                granularity=QuantizationGranularity.PER_GROUP, group_size=32
            ),
        )

        before = model.lm_head.weight.detach().clone()

        with me.reconstructed_weights(
            model, manager, verify_restoration=False
        ) as application:
            assert application.quantized_names

        # Unverified is not unrestored: the copy back still happens.
        assert torch.equal(model.lm_head.weight.detach(), before)

    def test_a_failed_restoration_is_raised_not_ignored(self, monkeypatch):
        model = model_quality.build_synthetic_model(seed=0)
        manager = QuantizationManager(
            "int8",
            QuantizationConfig(
                granularity=QuantizationGranularity.PER_GROUP, group_size=32
            ),
        )

        # Fault injection: the comparison is made to fail so the guard that
        # protects the next format's reference is exercised. Nothing in an
        # ordinary run reaches it, which is why it needs this.
        monkeypatch.setattr(torch, "equal", lambda first, second: False)

        with pytest.raises(RuntimeError, match="is no longer"):
            with me.reconstructed_weights(model, manager):
                pass


# ---------------------------------------------------------------------------
# corpus: the local file loaders
# ---------------------------------------------------------------------------

class TestCorpusSelection:

    def test_first_needs_at_least_one_document(self):
        with pytest.raises(ValueError, match="at least 1"):
            corpus_module.local_corpus().first(0)

    def test_first_takes_the_leading_documents(self):
        whole = corpus_module.local_corpus()
        part = whole.first(3)

        assert part.document_count == 3
        assert part.documents == whole.documents[:3]


class TestJsonlLoader:

    def write(self, path: Path, lines) -> Path:
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def test_blank_lines_are_skipped(self, tmp_path):
        path = self.write(
            tmp_path / "c.jsonl",
            ['{"text": "alpha text"}', "", '{"text": "beta text"}', "  "],
        )

        assert corpus_module.from_jsonl(path).document_count == 2

    def test_a_missing_file_is_refused_without_a_download(self, tmp_path):
        with pytest.raises(ValueError, match="Nothing is downloaded"):
            corpus_module.from_jsonl(tmp_path / "absent.jsonl")

    def test_invalid_json_names_the_line(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ["{not json}"])

        with pytest.raises(ValueError, match="c.jsonl:1 is not valid JSON"):
            corpus_module.from_jsonl(path)

    def test_a_non_object_record_names_the_line(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ['["alpha"]'])

        with pytest.raises(ValueError, match="is not a JSON object"):
            corpus_module.from_jsonl(path)

    def test_a_missing_field_lists_what_there_was(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ['{"content": "alpha"}'])

        with pytest.raises(ValueError, match=r"has no 'text' field"):
            corpus_module.from_jsonl(path)

    def test_a_non_string_field_is_refused(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ['{"text": 7}'])

        with pytest.raises(ValueError, match="is int, not a string"):
            corpus_module.from_jsonl(path)

    def test_whitespace_only_text_is_dropped(self, tmp_path):
        path = self.write(
            tmp_path / "c.jsonl", ['{"text": "   "}', '{"text": "alpha"}']
        )

        assert corpus_module.from_jsonl(path).document_count == 1

    def test_a_file_of_nothing_usable_is_refused(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ['{"text": "  "}'])

        with pytest.raises(ValueError, match="no non-empty documents"):
            corpus_module.from_jsonl(path)

    def test_max_documents_stops_reading(self, tmp_path):
        path = self.write(
            tmp_path / "c.jsonl",
            [f'{{"text": "document {index}"}}' for index in range(10)],
        )

        selected = corpus_module.from_jsonl(path, max_documents=2)

        assert selected.document_count == 2
        assert selected.texts == ["document 0", "document 1"]

    def test_another_field_name_is_honoured(self, tmp_path):
        path = self.write(tmp_path / "c.jsonl", ['{"content": "alpha"}'])

        assert corpus_module.from_jsonl(
            path, text_field="content"
        ).texts == ["alpha"]


class TestTextFileLoader:

    def test_a_missing_file_is_refused_without_a_download(self, tmp_path):
        with pytest.raises(ValueError, match="Nothing is downloaded"):
            corpus_module.from_text_file(tmp_path / "absent.txt")

    def test_blank_lines_separate_documents(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("alpha\n\nbeta\n\ngamma\n", encoding="utf-8")

        assert corpus_module.from_text_file(path).texts == [
            "alpha",
            "beta",
            "gamma",
        ]

    def test_an_empty_file_is_refused(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("\n\n   \n\n", encoding="utf-8")

        with pytest.raises(ValueError, match="is empty"):
            corpus_module.from_text_file(path)

    def test_max_documents_truncates(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("alpha\n\nbeta\n\ngamma", encoding="utf-8")

        assert corpus_module.from_text_file(
            path, max_documents=2
        ).texts == ["alpha", "beta"]

    def test_the_identifier_names_the_file(self, tmp_path):
        path = tmp_path / "corpus.txt"
        path.write_text("alpha", encoding="utf-8")

        assert corpus_module.from_text_file(path).identifier == (
            "text:corpus.txt"
        )
