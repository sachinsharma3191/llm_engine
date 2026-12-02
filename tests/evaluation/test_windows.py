"""Q10.12.10: sliding-window planning, and the guarantees it makes."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import windows
from custom_lllm_infereence_engine.engine.evaluation.windows import (
    BoundaryPolicy,
    WindowMode,
)


class TestParameterValidation:

    def test_equal_stride_and_context_is_non_overlapping(self):
        assert (
            windows.validate_window_parameters(8, 8)
            is WindowMode.NON_OVERLAPPING
        )

    def test_a_smaller_stride_overlaps(self):
        assert (
            windows.validate_window_parameters(8, 4)
            is WindowMode.OVERLAPPING
        )

    @pytest.mark.parametrize("context", [0, 1, -4])
    def test_a_context_below_two_is_refused(self, context):
        with pytest.raises(ValueError, match="at least 2"):
            windows.validate_window_parameters(context, 1)

    @pytest.mark.parametrize("stride", [0, -1])
    def test_a_non_positive_stride_is_refused(self, stride):
        with pytest.raises(ValueError, match="at least 1"):
            windows.validate_window_parameters(8, stride)

    def test_a_stride_above_the_context_is_refused(self):
        """It would skip tokens entirely rather than merely losing seams."""

        with pytest.raises(ValueError, match="exceeds context_length"):
            windows.validate_window_parameters(8, 9)

    @pytest.mark.parametrize("value", [2.5, True, "8"])
    def test_non_integer_parameters_are_refused(self, value):
        with pytest.raises(ValueError, match="must be an integer"):
            windows.validate_window_parameters(value, 1)


class TestCompleteCoverage:

    def test_the_documented_twenty_token_case(self):
        """20 tokens, overlapping: all 19 eligible targets scored once."""

        plan = windows.build_plan([20], context_length=8, stride=4)

        verification = plan.verify()

        assert plan.eligible_target_count == 19
        assert plan.scored_target_count == 19
        assert verification["duplicate_scores"] == 0
        assert verification["missing_eligible_targets"] == 0
        assert verification["complete_and_unique"] is True

    @pytest.mark.parametrize("stride", [1, 2, 3, 4, 5, 6, 7])
    def test_every_overlapping_stride_is_complete_and_unique(self, stride):
        plan = windows.build_plan([37], context_length=8, stride=stride)

        verification = plan.verify()

        assert verification["complete_and_unique"] is True
        assert plan.scored_target_count == 36

    @pytest.mark.parametrize("length", [2, 7, 8, 9, 16, 17, 100])
    def test_documents_around_the_context_boundary(self, length):
        plan = windows.build_plan([length], context_length=8, stride=4)

        assert plan.verify()["complete_and_unique"] is True
        assert plan.scored_target_count == length - 1

    def test_a_document_shorter_than_the_context_needs_one_window(self):
        plan = windows.build_plan([5], context_length=8, stride=4)

        assert plan.window_count == 1
        assert plan.scored_target_count == 4

    def test_a_document_equal_to_the_context_needs_one_window(self):
        plan = windows.build_plan([8], context_length=8, stride=4)

        assert plan.window_count == 1
        assert plan.scored_target_count == 7

    @pytest.mark.parametrize("length", [0, 1])
    def test_a_document_with_no_eligible_target_gets_no_window(self, length):
        """A forward pass would compute logits nothing is scored against."""

        plan = windows.build_plan([length], context_length=8, stride=4)

        assert plan.window_count == 0
        assert plan.scored_target_count == 0
        assert plan.eligible_target_count == 0

    def test_a_stride_of_one_still_scores_each_target_once(self):
        plan = windows.build_plan([12], context_length=4, stride=1)

        verification = plan.verify()

        assert verification["duplicate_scores"] == 0
        assert verification["missing_eligible_targets"] == 0


class TestNonOverlapping:

    def test_it_loses_one_target_per_seam_and_reports_it(self):
        plan = windows.build_plan([20], context_length=8, stride=8)

        verification = plan.verify()

        assert plan.mode is WindowMode.NON_OVERLAPPING
        assert verification["duplicate_scores"] == 0

        # Three windows, so two seams, so two eligible targets unscored.
        assert verification["missing_eligible_targets"] == 2
        assert verification["complete_and_unique"] is False

    def test_each_token_is_processed_once(self):
        plan = windows.build_plan([20], context_length=8, stride=8)

        assert plan.forward_processed_tokens == 20
        assert plan.as_dict()["reprocessing_factor"] == pytest.approx(1.0)

    def test_overlapping_costs_reprocessing(self):
        plan = windows.build_plan([64], context_length=16, stride=4)

        assert plan.forward_processed_tokens > plan.total_input_tokens
        assert plan.as_dict()["reprocessing_factor"] > 1.0


class TestMultipleDocuments:

    def test_documents_are_planned_independently(self):
        plan = windows.build_plan([10, 5, 20], context_length=8, stride=4)

        assert plan.verify()["complete_and_unique"] is True

        # Each document loses only its own first token.
        assert plan.eligible_target_count == 9 + 4 + 19

    def test_every_window_belongs_to_one_document(self):
        plan = windows.build_plan([10, 20], context_length=8, stride=4)

        documents = {window.document for window in plan.windows}

        assert documents == {0, 1}

    def test_a_continuous_stream_is_opt_in(self):
        independent = windows.build_plan(
            [10, 5, 20], context_length=8, stride=4
        )

        stream = windows.build_plan(
            [10, 5, 20],
            context_length=8,
            stride=4,
            boundary_policy=BoundaryPolicy.CONTINUOUS_STREAM,
        )

        # One pseudo-document loses one token instead of three losing one
        # each, so the stream has two more eligible targets.
        assert (
            stream.eligible_target_count
            == independent.eligible_target_count + 2
        )

    def test_max_documents_truncates(self):
        plan = windows.build_plan(
            [10, 10, 10], context_length=8, stride=4, max_documents=2
        )

        assert len(plan.document_lengths) == 2

    def test_max_documents_must_be_positive(self):
        with pytest.raises(ValueError, match="at least 1"):
            windows.build_plan([10], context_length=8, max_documents=0)

    def test_an_empty_corpus_is_refused(self):
        with pytest.raises(ValueError, match="at least one document"):
            windows.build_plan([], context_length=8)

    def test_a_negative_document_length_is_refused(self):
        with pytest.raises(ValueError, match="negative length"):
            windows.build_plan([-1], context_length=8)


class TestBudget:

    def test_max_evaluated_tokens_is_respected(self):
        plan = windows.build_plan(
            [100], context_length=8, stride=4, max_evaluated_tokens=10
        )

        assert plan.scored_target_count == 10

    def test_a_budget_above_the_corpus_changes_nothing(self):
        plan = windows.build_plan(
            [20], context_length=8, stride=4, max_evaluated_tokens=1000
        )

        assert plan.scored_target_count == 19


class TestWindowGeometry:

    def test_the_first_window_cannot_score_its_first_token(self):
        plan = windows.build_plan([10], context_length=8, stride=4)

        first = plan.windows[0]

        assert first.input_start == 0
        assert first.score_start == 1

    def test_later_windows_score_only_what_is_new(self):
        plan = windows.build_plan([20], context_length=8, stride=4)

        for previous, current in zip(plan.windows, plan.windows[1:]):
            assert current.score_start == previous.score_end

    def test_context_only_tokens_are_counted(self):
        plan = windows.build_plan([20], context_length=8, stride=4)

        second = plan.windows[1]

        assert second.context_only_count == 4
        assert second.scored_count == 4
        assert second.input_length == 8

    def test_target_masks_select_exactly_the_scored_range(self):
        plan = windows.build_plan([20], context_length=8, stride=4)

        for window in plan.windows:

            mask = windows.target_mask_for(window)

            assert mask.shape == (1, window.input_length - 1)
            assert int(mask.sum().item()) == window.scored_count

    def test_the_mask_offsets_match_the_scored_indices(self):
        plan = windows.build_plan([20], context_length=8, stride=4)

        window = plan.windows[2]

        start, end = window.target_mask_offsets()

        # Target index i predicts global position input_start + i + 1.
        assert window.input_start + start + 1 == window.score_start
        assert window.input_start + end + 1 == window.score_end

    def test_masks_across_windows_do_not_overlap(self):
        """The property that prevents double counting."""

        plan = windows.build_plan([20], context_length=8, stride=4)

        scored = []

        for window in plan.windows:

            mask = windows.target_mask_for(window)

            for offset in mask[0].nonzero().flatten().tolist():
                scored.append(window.input_start + offset + 1)

        assert len(scored) == len(set(scored))
        assert sorted(scored) == list(range(1, 20))


class TestReporting:

    def test_the_dictionary_carries_the_accounting(self):
        described = windows.build_plan(
            [20], context_length=8, stride=4
        ).as_dict()

        assert described["mode"] == "overlapping"
        assert described["overlap"] == 4
        assert described["scored_target_count"] == 19
        assert described["eligible_target_count"] == 19
        assert described["boundary_exclusions"] == 0
        assert described["duplicate_scores"] == 0
        assert described["complete_and_unique"] is True

    def test_non_overlapping_reports_its_exclusions(self):
        described = windows.build_plan(
            [20], context_length=8, stride=8
        ).as_dict()

        assert described["boundary_exclusions"] == 2
        assert described["complete_and_unique"] is False

    def test_the_verification_note_explains_the_difference(self):
        note = windows.build_plan([20], context_length=8, stride=8).verify()[
            "note"
        ]

        assert "non-overlapping" in note.lower()


class TestFingerprint:

    def test_it_is_stable(self):
        first = windows.corpus_fingerprint(["alpha", "beta"])
        second = windows.corpus_fingerprint(["alpha", "beta"])

        assert first["sha256"] == second["sha256"]

    def test_it_is_order_sensitive(self):
        """Document order changes a corpus perplexity under a continuous
        stream, so it must change the fingerprint."""

        first = windows.corpus_fingerprint(["alpha", "beta"])
        second = windows.corpus_fingerprint(["beta", "alpha"])

        assert first["sha256"] != second["sha256"]

    def test_it_counts_documents_and_characters(self):
        found = windows.corpus_fingerprint(["abc", "de"])

        assert found["document_count"] == 2
        assert found["total_characters"] == 5

    def test_an_empty_corpus_has_a_fingerprint(self):
        found = windows.corpus_fingerprint([])

        assert found["document_count"] == 0
        assert len(found["sha256"]) == 64
