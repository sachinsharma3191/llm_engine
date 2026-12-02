"""Q10.11: the divergence metrics, against independently computed values."""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation.logits_divergence import (
    DivergenceMetric,
    LogitsDivergenceAccumulator,
    LogitsDivergenceAnalyzer,
    LogitsDivergenceConfig,
    _row_intersection_size,
)
from custom_lllm_infereence_engine.engine.evaluation.positions import (
    PositionSelection,
)
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    ErrorMetrics,
)
from tests.evaluation.conftest import (
    DEVICE_IDS,
    DEVICES,
    FLOAT64_DEVICE_IDS,
    FLOAT64_DEVICES,
    jensen_shannon_from_probabilities,
    kl_from_probabilities,
    logits_for,
)

ALL = LogitsDivergenceConfig


def analyze(reference, candidate, **kwargs):
    """Analyze with a config narrowed to what a small vocabulary allows."""

    config = kwargs.pop("config", None) or LogitsDivergenceConfig(
        top_k=(1,), chunk_size=kwargs.pop("chunk_size", None)
    )

    return LogitsDivergenceAnalyzer(config).analyze(
        reference, candidate, **kwargs
    )


# ---------------------------------------------------------------------------
# Known values
# ---------------------------------------------------------------------------

class TestIdenticalLogits:

    def test_every_error_metric_is_exactly_zero(self):
        logits = torch.randn(2, 5, 64)

        result = analyze(logits, logits.clone())

        assert result.global_mae == 0.0
        assert result.max_absolute_error == 0.0
        assert result.global_rmse == 0.0
        assert result.global_relative_l2 == 0.0

    def test_cosine_is_one(self):
        logits = torch.randn(2, 5, 64)

        result = analyze(logits, logits.clone())

        assert result.global_cosine_similarity == pytest.approx(
            1.0, abs=1e-9
        )

    def test_the_divergences_are_zero(self):
        logits = torch.randn(2, 5, 64)

        result = analyze(logits, logits.clone())

        assert result.forward_kl_mean == pytest.approx(0.0, abs=1e-9)
        assert result.reverse_kl_mean == pytest.approx(0.0, abs=1e-9)
        assert result.jensen_shannon_mean == pytest.approx(0.0, abs=1e-9)

    def test_the_rankings_agree_completely(self):
        logits = torch.randn(2, 5, 64)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1, 5, 10))
        ).analyze(logits, logits.clone())

        assert result.top1_agreement == 1.0
        assert result.topk_overlap[5] == 1.0
        assert result.topk_overlap[10] == 1.0


class TestKnownErrorValues:

    def test_a_constant_offset(self):
        """Every logit shifted by 0.5: MAE and RMSE are both 0.5."""

        reference = torch.zeros(1, 4, 8)

        candidate = reference + 0.5

        result = analyze(reference, candidate)

        assert result.global_mae == pytest.approx(0.5)
        assert result.global_rmse == pytest.approx(0.5)
        assert result.max_absolute_error == pytest.approx(0.5)

    def test_a_hand_computed_pair(self):
        """reference [3, 4], candidate [0, 0].

        differences are 3 and 4; MAE = 3.5, RMSE = sqrt(12.5) = 3.5355...,
        relative L2 = 5 / 5 = 1, cosine undefined (candidate norm zero).
        """

        reference = torch.tensor([[3.0, 4.0]])
        candidate = torch.tensor([[0.0, 0.0]])

        result = analyze(reference, candidate)

        assert result.global_mae == pytest.approx(3.5)
        assert result.global_rmse == pytest.approx(math.sqrt(12.5))
        assert result.global_relative_l2 == pytest.approx(1.0)
        assert result.global_cosine_similarity is None

    def test_a_zero_reference_with_a_nonzero_candidate(self):
        """Relative L2 is genuinely infinite, and reported as such."""

        result = analyze(torch.zeros(1, 4), torch.ones(1, 4))

        assert result.global_relative_l2 == math.inf

    def test_both_zero_gives_zero_not_nan(self):
        result = analyze(torch.zeros(1, 4), torch.zeros(1, 4))

        assert result.global_relative_l2 == 0.0

    def test_cosine_of_opposed_vectors(self):
        reference = torch.tensor([[1.0, 0.0]])
        candidate = torch.tensor([[-1.0, 0.0]])

        result = analyze(reference, candidate)

        assert result.global_cosine_similarity == pytest.approx(-1.0)

    def test_cosine_of_orthogonal_vectors(self):
        result = analyze(
            torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
        )

        assert result.global_cosine_similarity == pytest.approx(0.0)

    def test_the_metrics_match_the_engines_own(self):
        """Q10.1-Q10.5 are the reference implementation; this must agree."""

        generator = torch.Generator().manual_seed(5)

        reference = torch.randn(3, 6, 128, generator=generator)
        candidate = torch.randn(3, 6, 128, generator=generator)

        engine = ErrorMetrics.compute(reference, candidate)

        result = analyze(reference, candidate)

        assert result.global_mae == pytest.approx(
            engine.mean_absolute_error, rel=1e-5
        )
        assert result.max_absolute_error == pytest.approx(
            engine.max_absolute_error, rel=1e-6
        )
        assert result.global_rmse == pytest.approx(
            engine.root_mean_squared_error, rel=1e-5
        )
        assert result.global_relative_l2 == pytest.approx(
            engine.relative_l2_error, rel=1e-5
        )
        assert result.global_cosine_similarity == pytest.approx(
            engine.cosine_similarity, rel=1e-4
        )


class TestKnownDivergences:

    def test_forward_and_reverse_kl_against_hand_computation(self):
        first = [0.5, 0.5]
        second = [0.9, 0.1]

        config = LogitsDivergenceConfig(
            metrics={
                DivergenceMetric.FORWARD_KL,
                DivergenceMetric.REVERSE_KL,
            },
            top_k=(1,),
            chunk_size=None,
        )

        result = LogitsDivergenceAnalyzer(config).analyze(
            logits_for(first), logits_for(second)
        )

        assert result.forward_kl_mean == pytest.approx(
            kl_from_probabilities(first, second), abs=1e-6
        )
        assert result.reverse_kl_mean == pytest.approx(
            kl_from_probabilities(second, first), abs=1e-6
        )

    def test_kl_is_asymmetric(self):
        first = [0.5, 0.5]
        second = [0.9, 0.1]

        result = analyze(logits_for(first), logits_for(second))

        assert result.forward_kl_mean != pytest.approx(
            result.reverse_kl_mean, abs=1e-4
        )

    def test_jensen_shannon_against_hand_computation(self):
        first = [0.5, 0.5]
        second = [0.9, 0.1]

        result = analyze(logits_for(first), logits_for(second))

        assert result.jensen_shannon_mean == pytest.approx(
            jensen_shannon_from_probabilities(first, second), abs=1e-6
        )

    def test_jensen_shannon_is_symmetric(self):
        first = logits_for([0.7, 0.2, 0.1])
        second = logits_for([0.1, 0.3, 0.6])

        forward = analyze(first, second).jensen_shannon_mean
        backward = analyze(second, first).jensen_shannon_mean

        assert forward == pytest.approx(backward, abs=1e-9)

    def test_jensen_shannon_is_bounded_by_ln_two(self):
        """The maximum, reached by disjoint distributions."""

        result = analyze(
            torch.tensor([[200.0, -200.0]]),
            torch.tensor([[-200.0, 200.0]]),
        )

        assert result.jensen_shannon_mean == pytest.approx(
            math.log(2), abs=1e-6
        )
        assert result.jensen_shannon_bound_violations == 0

    def test_jensen_shannon_distance_is_the_square_root(self):
        config = LogitsDivergenceConfig(
            top_k=(1,), jensen_shannon_distance=True
        )

        result = LogitsDivergenceAnalyzer(config).analyze(
            logits_for([0.5, 0.5]), logits_for([0.9, 0.1])
        )

        assert result.jensen_shannon_distance == pytest.approx(
            math.sqrt(result.jensen_shannon_mean)
        )

    def test_uniform_against_concentrated(self):
        """KL(uniform || concentrated) is large; the reverse is bounded."""

        width = 64

        uniform = torch.zeros(1, width)

        concentrated = torch.full((1, width), -20.0)
        concentrated[0, 0] = 20.0

        result = analyze(uniform, concentrated)

        assert result.forward_kl_mean > 10.0
        assert result.reverse_kl_mean < result.forward_kl_mean

    def test_nearly_identical_distributions_give_tiny_divergences(self):
        reference = torch.randn(1, 8, 128, dtype=torch.float64)

        candidate = reference + 1e-6

        result = analyze(reference, candidate)

        assert result.forward_kl_mean < 1e-10
        assert result.jensen_shannon_mean < 1e-10

    def test_roundoff_is_clamped_but_counted(self):
        """Identical inputs can give a tiny negative; it is zeroed and
        reported rather than hidden."""

        logits = torch.randn(1, 64, 512)

        result = analyze(logits, logits.clone())

        assert result.forward_kl_mean >= 0.0
        assert result.worst_negative_divergence <= 0.0
        assert result.roundoff_clamped_positions >= 0

    def test_extreme_finite_logits_do_not_produce_nan(self):
        reference = torch.tensor([[600.0, -600.0, 0.0]])
        candidate = torch.tensor([[599.0, -600.0, 1.0]])

        result = analyze(reference, candidate)

        for value in (
            result.forward_kl_mean,
            result.reverse_kl_mean,
            result.jensen_shannon_mean,
        ):
            assert math.isfinite(value)

    @pytest.mark.parametrize("shift", [0.0, 10.0, -10.0, 100.0])
    def test_divergences_are_shift_invariant(self, shift):
        generator = torch.Generator().manual_seed(3)

        reference = torch.randn(1, 4, 64, generator=generator, dtype=torch.float64)
        candidate = torch.randn(1, 4, 64, generator=generator, dtype=torch.float64)

        base = analyze(reference, candidate)
        shifted = analyze(reference + shift, candidate + shift)

        assert shifted.forward_kl_mean == pytest.approx(
            base.forward_kl_mean, abs=1e-9
        )
        assert shifted.jensen_shannon_mean == pytest.approx(
            base.jensen_shannon_mean, abs=1e-9
        )


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

class TestTopOneAgreement:

    def test_a_match_and_a_mismatch(self):
        reference = torch.tensor([[[3.0, 1.0, 2.0]], [[1.0, 3.0, 2.0]]])
        candidate = torch.tensor([[[3.0, 1.0, 2.0]], [[3.0, 1.0, 2.0]]])

        result = analyze(reference, candidate)

        assert result.top1_matching_positions == 1
        assert result.top1_mismatching_positions == 1
        assert result.top1_agreement == pytest.approx(0.5)

    def test_complete_disagreement(self):
        reference = torch.tensor([[5.0, 0.0]])
        candidate = torch.tensor([[0.0, 5.0]])

        result = analyze(reference, candidate)

        assert result.top1_agreement == 0.0

    def test_ties_resolve_to_the_lower_token_id(self):
        """Deterministic, and identical on every backend: topk's order for
        tied values is unspecified, so a stable sort is used instead."""

        tied = torch.zeros(1, 4, 8)

        result = LogitsDivergenceConfig(top_k=(1,), retain_token_ids=True)

        analyzed = LogitsDivergenceAnalyzer(result).analyze(
            tied, tied.clone()
        )

        assert analyzed.top1_agreement == 1.0
        assert analyzed.token_ids["reference_top1"] == [0, 0, 0, 0]

    def test_confidences_and_margin_are_reported(self):
        reference = torch.tensor([[4.0, 1.0, 0.0]])
        candidate = torch.tensor([[1.0, 4.0, 0.0]])

        result = analyze(reference, candidate)

        assert 0.0 < result.reference_top1_confidence_mean < 1.0
        assert 0.0 < result.candidate_top1_confidence_mean < 1.0

        # The reference's own top-1 beat its top-2 by 3 logits.
        assert result.reference_top1_margin_mean == pytest.approx(3.0)

        # The candidate assigns the reference's choice less probability than
        # its own.
        assert (
            result.candidate_at_reference_top1_mean
            < result.candidate_top1_confidence_mean
        )

    def test_a_single_entry_vocabulary_has_no_margin(self):
        single = torch.randn(1, 3, 1)

        result = analyze(single, single.clone())

        assert result.top1_agreement == 1.0
        assert result.reference_top1_margin_mean is None


class TestTopKOverlap:

    def test_a_known_intersection(self):
        """Reference top-3 is {0,1,2}; candidate's is {2,3,4}: overlap 1/3."""

        reference = torch.tensor([[9.0, 8.0, 7.0, 1.0, 0.0]])
        candidate = torch.tensor([[1.0, 0.0, 7.0, 9.0, 8.0]])

        config = LogitsDivergenceConfig(top_k=(3,), chunk_size=None)

        result = LogitsDivergenceAnalyzer(config).analyze(
            reference, candidate
        )

        assert result.topk_overlap[3] == pytest.approx(1 / 3)

    def test_complete_overlap(self):
        reference = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        candidate = torch.tensor([[0.3, 0.2, 0.1, 0.0]])

        config = LogitsDivergenceConfig(top_k=(2,), chunk_size=None)

        result = LogitsDivergenceAnalyzer(config).analyze(
            reference, candidate
        )

        assert result.topk_overlap[2] == 1.0

    def test_zero_overlap(self):
        reference = torch.tensor([[9.0, 8.0, 0.0, 1.0]])
        candidate = torch.tensor([[0.0, 1.0, 9.0, 8.0]])

        config = LogitsDivergenceConfig(top_k=(2,), chunk_size=None)

        result = LogitsDivergenceAnalyzer(config).analyze(
            reference, candidate
        )

        assert result.topk_overlap[2] == 0.0

    def test_overlap_at_one_equals_top1_agreement(self):
        """Required by construction, so it is checked."""

        generator = torch.Generator().manual_seed(8)

        reference = torch.randn(2, 10, 64, generator=generator)
        candidate = torch.randn(2, 10, 64, generator=generator)

        config = LogitsDivergenceConfig(top_k=(1, 5))

        result = LogitsDivergenceAnalyzer(config).analyze(
            reference, candidate
        )

        assert result.topk_overlap[1] == pytest.approx(
            result.top1_agreement, abs=1e-12
        )

    def test_overlap_at_the_vocabulary_size_is_one(self):
        """Every id is in both sets when K covers the vocabulary."""

        generator = torch.Generator().manual_seed(9)

        reference = torch.randn(1, 4, 16, generator=generator)
        candidate = torch.randn(1, 4, 16, generator=generator)

        config = LogitsDivergenceConfig(top_k=(16,), chunk_size=None)

        result = LogitsDivergenceAnalyzer(config).analyze(
            reference, candidate
        )

        assert result.topk_overlap[16] == pytest.approx(1.0)

    def test_k_above_the_vocabulary_is_refused(self):
        with pytest.raises(ValueError, match="vocabulary has only"):
            LogitsDivergenceAnalyzer(
                LogitsDivergenceConfig(top_k=(50,))
            ).analyze(torch.randn(1, 2, 10), torch.randn(1, 2, 10))

    @pytest.mark.parametrize("k", [0, -1])
    def test_a_non_positive_k_is_refused(self, k):
        with pytest.raises(ValueError, match="at least 1"):
            LogitsDivergenceConfig(top_k=(k,))

    def test_a_non_integer_k_is_refused(self):
        with pytest.raises(ValueError, match="must be integers"):
            LogitsDivergenceConfig(top_k=(2.5,))

    def test_row_intersection_counts_each_match_once(self):
        first = torch.tensor([[1, 5, 9], [2, 4, 6]])
        second = torch.tensor([[5, 1, 7], [8, 9, 6]])

        found = _row_intersection_size(first, second)

        assert found.tolist() == [2, 1]

    def test_row_intersection_refuses_mismatched_shapes(self):
        with pytest.raises(ValueError, match="same shape"):
            _row_intersection_size(
                torch.zeros(2, 3, dtype=torch.long),
                torch.zeros(2, 4, dtype=torch.long),
            )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

class TestStreaming:

    @pytest.mark.parametrize("chunk_size", [None, 1, 2, 3, 7, 11, 1000])
    def test_every_chunk_size_gives_the_same_answer(self, chunk_size):
        generator = torch.Generator().manual_seed(21)

        reference = torch.randn(3, 7, 128, generator=generator)
        candidate = torch.randn(3, 7, 128, generator=generator)

        unchunked = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(chunk_size=None)
        ).analyze(reference, candidate)

        chunked = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(chunk_size=chunk_size)
        ).analyze(reference, candidate)

        assert chunked.global_mae == pytest.approx(
            unchunked.global_mae, rel=1e-12
        )
        assert chunked.global_rmse == pytest.approx(
            unchunked.global_rmse, rel=1e-12
        )
        assert chunked.global_relative_l2 == pytest.approx(
            unchunked.global_relative_l2, rel=1e-12
        )
        assert chunked.global_cosine_similarity == pytest.approx(
            unchunked.global_cosine_similarity, rel=1e-12
        )
        assert chunked.forward_kl_mean == pytest.approx(
            unchunked.forward_kl_mean, rel=1e-9
        )
        assert chunked.jensen_shannon_mean == pytest.approx(
            unchunked.jensen_shannon_mean, rel=1e-9
        )
        assert (
            chunked.top1_matching_positions
            == unchunked.top1_matching_positions
        )
        assert chunked.topk_overlap == pytest.approx(
            unchunked.topk_overlap
        )

    def test_an_irregular_final_chunk_is_handled(self):
        """21 positions in chunks of 4 leaves a final chunk of 1."""

        generator = torch.Generator().manual_seed(22)

        reference = torch.randn(3, 7, 64, generator=generator)
        candidate = torch.randn(3, 7, 64, generator=generator)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(chunk_size=4, top_k=(1,))
        ).analyze(reference, candidate)

        assert result.evaluated_positions == 21

    def test_global_rmse_is_not_the_mean_of_per_position_rmse(self):
        """The specific error the accumulator is shaped to avoid."""

        generator = torch.Generator().manual_seed(23)

        reference = torch.randn(2, 8, 64, generator=generator)

        candidate = reference.clone()

        # One position made much worse than the rest, so the two
        # aggregations genuinely diverge.
        candidate[0, 0] += 50.0

        candidate[0, 1:] += 0.01

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(reference, candidate)

        mean_of_roots = result.per_position["rmse"].mean

        root_of_mean = result.global_rmse

        assert root_of_mean > mean_of_roots

    def test_global_mae_matches_the_mean_of_per_position_mae(self):
        """Equal mathematically, since every position is the same width."""

        generator = torch.Generator().manual_seed(24)

        reference = torch.randn(2, 6, 64, generator=generator)
        candidate = torch.randn(2, 6, 64, generator=generator)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(reference, candidate)

        assert result.global_mae == pytest.approx(
            result.per_position["mae"].mean, rel=1e-6
        )

    def test_per_position_statistics_are_available(self):
        generator = torch.Generator().manual_seed(25)

        reference = torch.randn(1, 20, 64, generator=generator)
        candidate = torch.randn(1, 20, 64, generator=generator)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(reference, candidate)

        statistics = result.per_position["rmse"]

        assert statistics.count == 20
        assert statistics.minimum <= statistics.median <= statistics.maximum
        assert statistics.median <= statistics.p95 <= statistics.maximum

    def test_retention_can_be_switched_off(self):
        generator = torch.Generator().manual_seed(26)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(
                top_k=(1,), retain_per_position=False
            )
        ).analyze(
            torch.randn(1, 6, 32, generator=generator),
            torch.randn(1, 6, 32, generator=generator),
        )

        assert result.per_position == {}
        assert result.global_mae is not None

    def test_per_sequence_rows_cover_each_contributing_sequence(self):
        generator = torch.Generator().manual_seed(27)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1,))
        ).analyze(
            torch.randn(3, 4, 32, generator=generator),
            torch.randn(3, 4, 32, generator=generator),
            attention_mask=torch.tensor(
                [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]
            ),
        )

        assert len(result.per_sequence) == 3
        assert [row["sequence"] for row in result.per_sequence] == [0, 1, 2]
        assert [row["elements"] for row in result.per_sequence] == [
            128,
            64,
            32,
        ]

    def test_an_accumulator_is_order_independent(self):
        """Sums are associative, so the position order cannot matter."""

        generator = torch.Generator().manual_seed(28)

        reference = torch.randn(10, 32, generator=generator)
        candidate = torch.randn(10, 32, generator=generator)

        config = LogitsDivergenceConfig(
            metrics={DivergenceMetric.MAE, DivergenceMetric.RMSE},
            top_k=(1,),
        )

        forward = LogitsDivergenceAccumulator(
            config, torch.device("cpu"), torch.float64, 1, 32
        )

        forward.update(
            reference, candidate, torch.zeros(10, dtype=torch.long)
        )

        reversed_order = LogitsDivergenceAccumulator(
            config, torch.device("cpu"), torch.float64, 1, 32
        )

        flipped = torch.arange(9, -1, -1)

        reversed_order.update(
            reference[flipped],
            candidate[flipped],
            torch.zeros(10, dtype=torch.long),
        )

        assert forward.global_rmse == pytest.approx(
            reversed_order.global_rmse, rel=1e-12
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:

    def test_mismatched_shapes_are_refused(self):
        with pytest.raises(ValueError, match="Shapes differ"):
            analyze(torch.randn(1, 4, 8), torch.randn(1, 5, 8))

    def test_mismatched_vocabularies_are_named_as_such(self):
        with pytest.raises(ValueError, match="Vocabulary sizes differ"):
            analyze(torch.randn(1, 4, 8), torch.randn(1, 4, 16))

    def test_a_device_mismatch_is_refused(self):
        if len(DEVICES) < 2:
            pytest.skip("needs two devices")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            analyze(
                torch.randn(1, 4, 8, device=DEVICES[0]),
                torch.randn(1, 4, 8, device=DEVICES[1]),
            )

    def test_an_integer_dtype_is_refused(self):
        with pytest.raises(ValueError, match="does not accept"):
            analyze(
                torch.zeros(1, 4, 8, dtype=torch.long),
                torch.zeros(1, 4, 8, dtype=torch.long),
            )

    def test_nan_at_an_evaluated_position_is_refused(self):
        reference = torch.randn(1, 3, 8)

        candidate = reference.clone()
        candidate[0, 1, 0] = float("nan")

        with pytest.raises(ValueError, match="refused rather than masked"):
            analyze(reference, candidate)

    def test_nan_at_an_excluded_position_is_ignored(self):
        """Documented policy: excluded positions are never read."""

        reference = torch.randn(1, 3, 8)

        candidate = reference.clone()
        candidate[0, 2, :] = float("nan")

        result = analyze(
            reference,
            candidate,
            attention_mask=torch.tensor([[1, 1, 0]]),
        )

        assert result.evaluated_positions == 2
        assert result.global_mae == 0.0

    def test_no_metrics_requested_is_refused(self):
        with pytest.raises(ValueError, match="No metrics requested"):
            LogitsDivergenceConfig(metrics=frozenset())

    @pytest.mark.parametrize("size", [0, -5])
    def test_an_invalid_chunk_size_is_refused(self, size):
        with pytest.raises(ValueError, match="positive integer or None"):
            LogitsDivergenceConfig(chunk_size=size)

    def test_a_negative_roundoff_tolerance_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            LogitsDivergenceConfig(roundoff_tolerance=-1.0)

    def test_inputs_are_not_modified(self):
        reference = torch.randn(2, 4, 16)
        candidate = torch.randn(2, 4, 16)

        before = (reference.clone(), candidate.clone())

        analyze(reference, candidate)

        assert torch.equal(reference, before[0])
        assert torch.equal(candidate, before[1])


# ---------------------------------------------------------------------------
# Shapes, masks and devices
# ---------------------------------------------------------------------------

class TestShapesAndMasks:

    @pytest.mark.parametrize(
        "shape", [(16,), (4, 16), (2, 3, 16)], ids=["1d", "2d", "3d"]
    )
    def test_every_rank_is_accepted(self, shape):
        reference = torch.randn(*shape)

        result = analyze(reference, reference.clone())

        assert result.global_mae == 0.0
        assert result.vocabulary_size == 16

    def test_last_valid_with_left_padding(self):
        generator = torch.Generator().manual_seed(31)

        reference = torch.randn(2, 4, 32, generator=generator)
        candidate = torch.randn(2, 4, 32, generator=generator)

        result = analyze(
            reference,
            candidate,
            attention_mask=torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]]),
            selection=PositionSelection.LAST_VALID,
        )

        assert result.evaluated_positions == 2
        assert result.position_selection == "last_valid"

    def test_selected_positions(self):
        generator = torch.Generator().manual_seed(32)

        result = analyze(
            torch.randn(1, 5, 32, generator=generator),
            torch.randn(1, 5, 32, generator=generator),
            evaluation_mask=torch.tensor([[1, 0, 1, 0, 1]]),
        )

        assert result.evaluated_positions == 3
        assert result.position_selection == "explicit"

    def test_a_non_contiguous_input_is_handled(self):
        base = torch.randn(32, 6, 4)

        reference = base.permute(2, 1, 0)

        assert reference.is_contiguous() is False

        result = analyze(reference, reference.clone())

        assert result.global_mae == 0.0
        assert result.vocabulary_size == 32


class TestBackends:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_float32_on_every_device(self, device):
        generator = torch.Generator().manual_seed(41)

        reference = torch.randn(2, 5, 64, generator=generator).to(device)
        candidate = torch.randn(2, 5, 64, generator=generator).to(device)

        result = analyze(reference, candidate)

        assert result.device.startswith(device.type)
        assert math.isfinite(result.global_mae)

    @pytest.mark.parametrize(
        "device", FLOAT64_DEVICES, ids=FLOAT64_DEVICE_IDS
    )
    def test_float64_where_supported(self, device):
        reference = torch.randn(1, 4, 32, dtype=torch.float64).to(device)

        result = analyze(reference, reference.clone())

        assert result.metric_dtype == "torch.float64"

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
    )
    def test_sixteen_bit_inputs_are_promoted_on_every_device(
        self, device, dtype
    ):
        generator = torch.Generator().manual_seed(42)

        reference = (
            torch.randn(1, 4, 64, generator=generator).to(dtype).to(device)
        )
        candidate = (
            torch.randn(1, 4, 64, generator=generator).to(dtype).to(device)
        )

        result = analyze(reference, candidate)

        assert result.metric_dtype == "torch.float32"
        assert result.dtype_policy == "promoted"
        assert result.input_dtype == str(dtype)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_accumulation_dtype_reflects_the_device(self, device):
        """float64 sums where available; float32 on MPS, reported either
        way rather than assumed."""

        from custom_lllm_infereence_engine.engine.evaluation import (
            distributions,
        )

        result = analyze(
            torch.randn(1, 4, 32, device=device),
            torch.randn(1, 4, 32, device=device),
        )

        expected = (
            "torch.float64"
            if distributions.device_supports_float64(device)
            else "torch.float32"
        )

        assert result.accumulation_dtype == expected

    def test_cpu_and_mps_agree_within_float32_tolerance(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        generator = torch.Generator().manual_seed(43)

        reference = torch.randn(2, 8, 256, generator=generator)
        candidate = torch.randn(2, 8, 256, generator=generator)

        on_cpu = analyze(reference, candidate)
        on_mps = analyze(reference.to("mps"), candidate.to("mps"))

        assert on_mps.global_mae == pytest.approx(
            on_cpu.global_mae, rel=1e-5
        )
        assert on_mps.forward_kl_mean == pytest.approx(
            on_cpu.forward_kl_mean, rel=1e-5
        )
        assert on_mps.top1_agreement == on_cpu.top1_agreement

    def test_float64_accumulation_is_refused_on_mps(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        with pytest.raises(ValueError, match="no float64"):
            LogitsDivergenceAnalyzer(
                LogitsDivergenceConfig(
                    top_k=(1,), accumulation_dtype=torch.float64
                )
            ).analyze(
                torch.randn(1, 2, 16, device="mps"),
                torch.randn(1, 2, 16, device="mps"),
            )


class TestReporting:

    def test_the_result_serializes_without_invalid_json(self):
        import json

        generator = torch.Generator().manual_seed(51)

        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1, 5))
        ).analyze(
            torch.randn(2, 4, 64, generator=generator),
            torch.randn(2, 4, 64, generator=generator),
        )

        text = json.dumps(result.as_dict(), allow_nan=False)

        assert "NaN" not in text
        assert "Infinity" not in text

    def test_the_aggregation_note_distinguishes_the_two_forms(self):
        result = analyze(torch.randn(1, 3, 16), torch.randn(1, 3, 16))

        assert "root of a" in result.aggregation_note

    def test_the_execution_note_refuses_to_claim_quantized_inference(self):
        result = analyze(torch.randn(1, 3, 16), torch.randn(1, 3, 16))

        assert "not native quantized inference" in result.execution_note

    def test_the_summary_mentions_every_headline_metric(self):
        result = LogitsDivergenceAnalyzer(
            LogitsDivergenceConfig(top_k=(1, 5))
        ).analyze(torch.randn(1, 4, 64), torch.randn(1, 4, 64))

        text = result.summary()

        for expected in ("MAE", "RMSE", "forward KL", "top-1", "overlap@5"):
            assert expected in text
