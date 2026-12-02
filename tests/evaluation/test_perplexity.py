"""Q10.12: NLL, cross-entropy, perplexity and its aggregation."""

import json
import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import perplexity as pp
from custom_lllm_infereence_engine.engine.evaluation.perplexity import (
    LogitsAlignment,
    PerplexityAccumulator,
    PerplexityConfig,
    PerplexityEvaluator,
)
from tests.evaluation.conftest import (
    DEVICE_IDS,
    DEVICES,
    FLOAT64_DEVICE_IDS,
    FLOAT64_DEVICES,
)


def logits_with_probability(probability: float, width: int = 2):
    """Logits whose softmax gives the target exactly ``probability``."""

    remainder = (1.0 - probability) / (width - 1)

    return torch.tensor(
        [[math.log(probability)] + [math.log(remainder)] * (width - 1)],
        dtype=torch.float64,
    )


class TestNegativeLogLikelihood:

    @pytest.mark.parametrize(
        ("probability", "expected"),
        [(1.0, 0.0), (0.5, math.log(2)), (0.25, math.log(4))],
        ids=["p=1", "p=0.5", "p=0.25"],
    )
    def test_known_probabilities(self, probability, expected):
        if probability == 1.0:
            logits = torch.tensor([[0.0, -1e30]], dtype=torch.float64)
        else:
            logits = logits_with_probability(probability)

        found = pp.token_nll(logits, torch.tensor([0])).item()

        assert found == pytest.approx(expected, abs=1e-9)

    def test_a_uniform_row_gives_log_of_the_width(self):
        for width in (2, 10, 1000):

            found = pp.token_nll(
                torch.zeros(1, width, dtype=torch.float64),
                torch.tensor([0]),
            ).item()

            assert found == pytest.approx(math.log(width), abs=1e-12)

    def test_it_equals_cross_entropy(self):
        generator = torch.Generator().manual_seed(1)

        logits = torch.randn(64, 500, generator=generator, dtype=torch.float64)
        targets = torch.randint(0, 500, (64,), generator=generator)

        stable = pp.token_nll(logits, targets)
        torch_version = pp.cross_entropy(logits, targets)

        assert torch.allclose(stable, torch_version, atol=1e-12)

    def test_it_equals_gathered_log_softmax(self):
        generator = torch.Generator().manual_seed(2)

        logits = torch.randn(32, 200, generator=generator, dtype=torch.float64)
        targets = torch.randint(0, 200, (32,), generator=generator)

        stable = pp.token_nll(logits, targets)

        gathered = -torch.nn.functional.log_softmax(logits, dim=-1).gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(-1)

        assert torch.allclose(stable, gathered, atol=1e-12)

    def test_extreme_logits_stay_finite(self):
        """The logsumexp form never forms a probability, so nothing
        underflows."""

        logits = torch.tensor([[800.0, -800.0, 0.0]], dtype=torch.float64)

        for target in (0, 1, 2):

            found = pp.token_nll(logits, torch.tensor([target])).item()

            assert math.isfinite(found)

    def test_a_shift_leaves_the_loss_unchanged(self):
        generator = torch.Generator().manual_seed(3)

        logits = torch.randn(16, 128, generator=generator, dtype=torch.float64)
        targets = torch.randint(0, 128, (16,), generator=generator)

        base = pp.token_nll(logits, targets)
        shifted = pp.token_nll(logits + 500.0, targets)

        assert torch.allclose(base, shifted, atol=1e-9)

    def test_cross_entropy_reductions(self):
        logits = torch.zeros(4, 10, dtype=torch.float64)
        targets = torch.zeros(4, dtype=torch.long)

        expected = math.log(10)

        assert pp.cross_entropy(
            logits, targets, reduction="none"
        ).shape == (4,)
        assert pp.cross_entropy(
            logits, targets, reduction="sum"
        ).item() == pytest.approx(4 * expected)
        assert pp.cross_entropy(
            logits, targets, reduction="mean"
        ).item() == pytest.approx(expected)

    def test_an_invalid_reduction_is_refused(self):
        with pytest.raises(ValueError, match="reduction must be"):
            pp.cross_entropy(
                torch.zeros(1, 4), torch.zeros(1, dtype=torch.long),
                reduction="median",
            )


class TestPerplexity:

    @pytest.mark.parametrize(
        ("mean_nll", "expected"),
        [(0.0, 1.0), (math.log(2), 2.0), (math.log(4), 4.0), (1.0, math.e)],
    )
    def test_known_means(self, mean_nll, expected):
        assert pp.perplexity_of(mean_nll) == pytest.approx(expected)

    def test_the_minimum_is_one(self):
        assert pp.perplexity_of(0.0) == 1.0

    def test_a_huge_mean_overflows_to_infinity(self):
        """Reported as infinite, not clamped: the mean NLL is preserved so
        the information is not lost."""

        assert pp.perplexity_of(800.0) == math.inf

    def test_none_propagates(self):
        assert pp.perplexity_of(None) is None

    def test_a_uniform_model_has_perplexity_equal_to_the_vocabulary(self):
        for width in (2, 10, 1000):

            logits = torch.zeros(1, 6, width, dtype=torch.float64)
            ids = torch.randint(0, width, (1, 6))

            result = PerplexityEvaluator(
                PerplexityConfig(chunk_size=None)
            ).evaluate(logits, LogitsAlignment.CAUSAL, input_ids=ids)

            assert result.mean_nll == pytest.approx(
                math.log(width), abs=1e-9
            )
            assert result.perplexity == pytest.approx(width, rel=1e-9)


class TestCausalAlignment:

    def test_the_documented_example(self):
        """input_ids [101, 205, 309, 412, 518] gives targets
        [205, 309, 412, 518] at prediction positions [0, 1, 2, 3]."""

        ids = torch.tensor([[101, 205, 309, 412, 518]])

        aligned = pp.prepare_targets(
            torch.randn(1, 5, 600), LogitsAlignment.CAUSAL, input_ids=ids
        )

        assert aligned.targets.tolist() == [205, 309, 412, 518]
        assert aligned.scored_length == 4
        assert aligned.structurally_unscorable == 1

    def test_the_aligned_mode_does_not_shift(self):
        targets = torch.tensor([[7, 8, 9]])

        aligned = pp.prepare_targets(
            torch.randn(1, 3, 20), LogitsAlignment.ALIGNED, targets=targets
        )

        assert aligned.targets.tolist() == [7, 8, 9]
        assert aligned.scored_length == 3
        assert aligned.structurally_unscorable == 0

    def test_causal_with_targets_is_refused(self):
        """The double-shift mistake, refused rather than computed."""

        with pytest.raises(ValueError, match="shift them a second time"):
            pp.prepare_targets(
                torch.randn(1, 5, 20),
                LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 5, dtype=torch.long),
                targets=torch.zeros(1, 4, dtype=torch.long),
            )

    def test_aligned_with_input_ids_is_refused(self):
        with pytest.raises(ValueError, match="takes targets, not input_ids"):
            pp.prepare_targets(
                torch.randn(1, 4, 20),
                LogitsAlignment.ALIGNED,
                input_ids=torch.zeros(1, 4, dtype=torch.long),
            )

    def test_causal_needs_input_ids(self):
        with pytest.raises(ValueError, match="needs input_ids"):
            pp.prepare_targets(
                torch.randn(1, 4, 20), LogitsAlignment.CAUSAL
            )

    def test_aligned_needs_targets(self):
        with pytest.raises(ValueError, match="needs targets"):
            pp.prepare_targets(
                torch.randn(1, 4, 20), LogitsAlignment.ALIGNED
            )

    def test_a_single_token_sequence_cannot_be_scored_causally(self):
        with pytest.raises(ValueError, match="at least 2 positions"):
            pp.prepare_targets(
                torch.randn(1, 1, 20),
                LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 1, dtype=torch.long),
            )

    @pytest.mark.parametrize(
        ("mask", "expected_valid", "label"),
        [
            ([[1, 1, 1, 0, 0]], 2, "right padding"),
            ([[0, 0, 1, 1, 1]], 2, "left padding"),
            ([[1, 1, 1, 1, 1]], 4, "no padding"),
            ([[1, 0, 1, 0, 1]], 0, "non-contiguous"),
        ],
    )
    def test_both_the_position_and_its_target_must_be_real(
        self, mask, expected_valid, label
    ):
        """The intersection of the mask shifted both ways. Checking only one
        side would score a position against a pad token."""

        if expected_valid == 0:
            with pytest.raises(ValueError, match="No targets are valid"):
                pp.prepare_targets(
                    torch.randn(1, 5, 20),
                    LogitsAlignment.CAUSAL,
                    input_ids=torch.zeros(1, 5, dtype=torch.long),
                    attention_mask=torch.tensor(mask),
                )
            return

        aligned = pp.prepare_targets(
            torch.randn(1, 5, 20),
            LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 5, dtype=torch.long),
            attention_mask=torch.tensor(mask),
        )

        assert aligned.valid_count == expected_valid, label

    def test_a_target_mask_narrows_further(self):
        aligned = pp.prepare_targets(
            torch.randn(1, 5, 20),
            LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 5, dtype=torch.long),
            target_mask=torch.tensor([[1, 0, 1, 0]]),
        )

        assert aligned.valid_count == 2

    def test_out_of_range_targets_are_refused(self):
        with pytest.raises(ValueError, match="outside the vocabulary"):
            pp.prepare_targets(
                torch.randn(1, 3, 10),
                LogitsAlignment.ALIGNED,
                targets=torch.tensor([[0, 5, 99]]),
            )

    def test_a_float_target_tensor_is_refused(self):
        with pytest.raises(ValueError, match="integer dtype"):
            pp.prepare_targets(
                torch.randn(1, 3, 10),
                LogitsAlignment.ALIGNED,
                targets=torch.zeros(1, 3),
            )

    def test_targets_on_the_wrong_device_are_refused(self):
        if len(DEVICES) < 2:
            pytest.skip("needs two devices")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            pp.prepare_targets(
                torch.randn(1, 3, 10, device=DEVICES[0]),
                LogitsAlignment.ALIGNED,
                targets=torch.zeros(1, 3, dtype=torch.long, device=DEVICES[1]),
            )

    def test_inputs_are_not_modified(self):
        logits = torch.randn(1, 4, 16)
        ids = torch.randint(0, 16, (1, 4))

        before = (logits.clone(), ids.clone())

        pp.prepare_targets(logits, LogitsAlignment.CAUSAL, input_ids=ids)

        assert torch.equal(logits, before[0])
        assert torch.equal(ids, before[1])


class TestAggregation:

    def test_the_documented_two_batch_case(self):
        """100 tokens at NLL 1 and 900 at NLL 3: total 2800 over 1000
        tokens, mean 2.8, perplexity exp(2.8)."""

        accumulator = PerplexityAccumulator()

        accumulator.update(torch.full((100,), 1.0, dtype=torch.float64))
        accumulator.update(torch.full((900,), 3.0, dtype=torch.float64))

        assert accumulator.total_nll == pytest.approx(2800.0)
        assert accumulator.total_tokens == 1000
        assert accumulator.mean_nll == pytest.approx(2.8)
        assert accumulator.perplexity == pytest.approx(math.exp(2.8))

    def test_averaging_batch_perplexities_is_wrong(self):
        """Stated as a test so the difference is on the record."""

        correct = math.exp(2.8)

        wrong = (math.exp(1.0) + math.exp(3.0)) / 2

        assert wrong != pytest.approx(correct, rel=1e-3)
        assert wrong < correct

    def test_unequal_batches_are_token_weighted(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.tensor([0.0], dtype=torch.float64))
        accumulator.update(
            torch.full((999,), 10.0, dtype=torch.float64)
        )

        # Token-weighted, so the single easy token barely moves the mean.
        assert accumulator.mean_nll == pytest.approx(9990.0 / 1000.0)

    def test_merging_is_exact(self):
        first = PerplexityAccumulator()
        first.update(torch.full((100,), 1.0, dtype=torch.float64))

        second = PerplexityAccumulator()
        second.update(torch.full((900,), 3.0, dtype=torch.float64))

        first.merge(second)

        assert first.mean_nll == pytest.approx(2.8)
        assert first.total_tokens == 1000

    def test_reset_clears_everything(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.ones(10, dtype=torch.float64))

        accumulator.reset()

        assert accumulator.total_tokens == 0
        assert accumulator.mean_nll is None
        assert accumulator.perplexity is None

    def test_zero_tokens_gives_no_perplexity(self):
        result = PerplexityAccumulator().finalize(
            100, "torch.float32", "cpu"
        )

        assert result.perplexity is None
        assert result.is_defined is False
        assert "no valid target tokens" in result.undefined_reason

    def test_per_document_rows_are_token_weighted(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(
            torch.full((10,), 1.0, dtype=torch.float64), document="a"
        )
        accumulator.update(
            torch.full((90,), 3.0, dtype=torch.float64), document="b"
        )

        result = accumulator.finalize(100, "torch.float64", "cpu")

        rows = {row["document"]: row for row in result.per_document}

        assert rows["a"]["mean_nll"] == pytest.approx(1.0)
        assert rows["b"]["mean_nll"] == pytest.approx(3.0)
        assert rows["a"]["perplexity"] == pytest.approx(math.e)

    def test_the_macro_average_is_not_the_corpus_perplexity(self):
        """Named separately because conflating them flatters a corpus with
        short hard documents."""

        accumulator = PerplexityAccumulator()

        accumulator.update(
            torch.full((10,), 1.0, dtype=torch.float64), document="a"
        )
        accumulator.update(
            torch.full((990,), 3.0, dtype=torch.float64), document="b"
        )

        corpus = accumulator.perplexity

        macro = accumulator.macro_average_document_perplexity

        assert macro == pytest.approx(
            (math.exp(1.0) + math.exp(3.0)) / 2
        )
        assert macro != pytest.approx(corpus, rel=1e-3)

    def test_per_category_aggregation(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(
            torch.full((5,), 2.0, dtype=torch.float64), category="code"
        )
        accumulator.update(
            torch.full((5,), 4.0, dtype=torch.float64), category="prose"
        )

        result = accumulator.finalize(100, "torch.float64", "cpu")

        rows = {row["category"]: row for row in result.per_category}

        assert rows["code"]["mean_nll"] == pytest.approx(2.0)
        assert rows["prose"]["mean_nll"] == pytest.approx(4.0)

    def test_bits_per_token_is_nats_over_ln_two(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(
            torch.full((4,), math.log(2), dtype=torch.float64)
        )

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert result.bits_per_token == pytest.approx(1.0)

    def test_geometric_and_arithmetic_mean_probability_differ(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(torch.tensor([0.1, 5.0], dtype=torch.float64))

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert result.geometric_mean_probability == pytest.approx(
            1.0 / result.perplexity
        )
        assert (
            result.arithmetic_mean_probability
            > result.geometric_mean_probability
        )

    def test_percentiles_are_available_when_retained(self):
        accumulator = PerplexityAccumulator()

        accumulator.update(
            torch.arange(100, dtype=torch.float64) / 10.0
        )

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert result.per_token.count == 100
        assert result.per_token.median <= result.per_token.p95
        assert result.per_token.p95 <= result.per_token.p99
        assert result.per_token.p99 <= result.per_token.maximum

    def test_retention_can_be_switched_off(self):
        accumulator = PerplexityAccumulator(
            PerplexityConfig(retain_per_token=False)
        )

        accumulator.update(torch.ones(10, dtype=torch.float64))

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert result.per_token.count == 0
        assert result.mean_nll == pytest.approx(1.0)


class TestStreamingEquivalence:

    @pytest.mark.parametrize("chunk_size", [None, 1, 3, 8, 1000])
    def test_chunking_does_not_change_the_result(self, chunk_size):
        generator = torch.Generator().manual_seed(61)

        logits = torch.randn(2, 11, 64, generator=generator, dtype=torch.float64)
        ids = torch.randint(0, 64, (2, 11), generator=generator)

        unchunked = PerplexityEvaluator(
            PerplexityConfig(chunk_size=None)
        ).evaluate(logits, LogitsAlignment.CAUSAL, input_ids=ids)

        chunked = PerplexityEvaluator(
            PerplexityConfig(chunk_size=chunk_size)
        ).evaluate(logits, LogitsAlignment.CAUSAL, input_ids=ids)

        assert chunked.total_nll == pytest.approx(
            unchunked.total_nll, rel=1e-12
        )
        assert chunked.valid_tokens == unchunked.valid_tokens
        assert chunked.perplexity == pytest.approx(
            unchunked.perplexity, rel=1e-12
        )

    def test_a_shared_accumulator_sums_across_batches(self):
        generator = torch.Generator().manual_seed(62)

        accumulator = PerplexityAccumulator()

        evaluator = PerplexityEvaluator()

        total_tokens = 0

        for _ in range(3):

            logits = torch.randn(1, 6, 32, generator=generator, dtype=torch.float64)
            ids = torch.randint(0, 32, (1, 6), generator=generator)

            result = evaluator.evaluate(
                logits,
                LogitsAlignment.CAUSAL,
                input_ids=ids,
                accumulator=accumulator,
            )

            total_tokens += 5

            assert result.valid_tokens == total_tokens

        assert accumulator.total_tokens == 15


class TestComparison:

    def test_the_documented_comparison(self):
        """Reference 10, candidate 12: absolute 2, relative 20%, ratio
        1.2."""

        reference = _result_with_perplexity(10.0)
        candidate = _result_with_perplexity(12.0)

        comparison = pp.compare(reference, candidate)

        assert comparison.absolute_change == pytest.approx(2.0, abs=1e-9)
        assert comparison.relative_change_percent == pytest.approx(
            20.0, abs=1e-9
        )
        assert comparison.ratio == pytest.approx(1.2, abs=1e-9)
        assert comparison.direction == "worse"

    def test_an_improvement_is_reported_as_such(self):
        """Quantization is not assumed to make perplexity worse."""

        comparison = pp.compare(
            _result_with_perplexity(10.0), _result_with_perplexity(8.0)
        )

        assert comparison.relative_change_percent == pytest.approx(
            -20.0, abs=1e-9
        )
        assert comparison.direction == "better"

    def test_identical_perplexity_is_unchanged(self):
        comparison = pp.compare(
            _result_with_perplexity(10.0), _result_with_perplexity(10.0)
        )

        assert comparison.direction == "unchanged"
        assert comparison.ratio == pytest.approx(1.0)

    def test_the_ratio_comes_from_the_nll_delta(self):
        """exp(delta) is exact where dividing two perplexities is not."""

        reference = _result_with_perplexity(10.0)
        candidate = _result_with_perplexity(12.0)

        comparison = pp.compare(reference, candidate)

        assert comparison.ratio == pytest.approx(
            math.exp(comparison.delta_mean_nll), rel=1e-12
        )

    def test_an_infinite_candidate_still_has_a_defined_delta(self):
        reference = _result_with_mean_nll(2.0)
        candidate = _result_with_mean_nll(800.0)

        comparison = pp.compare(reference, candidate)

        assert comparison.candidate_perplexity == math.inf
        assert comparison.delta_mean_nll == pytest.approx(798.0)
        assert comparison.ratio == math.inf

    def test_different_token_counts_are_marked_incomparable(self):
        reference = _result_with_mean_nll(2.0, tokens=100)
        candidate = _result_with_mean_nll(2.0, tokens=200)

        comparison = pp.compare(reference, candidate)

        assert comparison.comparable is False
        assert "different token counts" in comparison.note

    def test_an_undefined_side_gives_no_change(self):
        empty = PerplexityAccumulator().finalize(
            100, "torch.float64", "cpu"
        )

        comparison = pp.compare(empty, _result_with_mean_nll(2.0))

        assert comparison.ratio is None
        assert comparison.comparable is False

    def test_bits_per_token_change(self):
        comparison = pp.compare(
            _result_with_mean_nll(math.log(2)),
            _result_with_mean_nll(math.log(4)),
        )

        assert comparison.delta_bits_per_token == pytest.approx(1.0)

    def test_the_serialized_form_is_valid_json(self):
        comparison = pp.compare(
            _result_with_mean_nll(2.0), _result_with_mean_nll(800.0)
        )

        text = json.dumps(comparison.as_dict(), allow_nan=False)

        assert "Infinity" not in text
        assert (
            json.loads(text)["candidate_perplexity_status"]
            == "positive_infinity"
        )


def _result_with_mean_nll(mean_nll: float, tokens: int = 1000):

    accumulator = PerplexityAccumulator()

    accumulator.update(
        torch.full((tokens,), mean_nll, dtype=torch.float64)
    )

    return accumulator.finalize(500, "torch.float64", "cpu")


def _result_with_perplexity(perplexity: float, tokens: int = 1000):

    return _result_with_mean_nll(math.log(perplexity), tokens)


class TestDiagnostics:

    def test_target_ranking_accuracy(self):
        """A model that always ranks the target first scores 100%."""

        width = 20

        logits = torch.full((1, 5, width), -10.0, dtype=torch.float64)

        ids = torch.arange(5).reshape(1, 5)

        for position in range(4):
            logits[0, position, ids[0, position + 1]] = 10.0

        result = PerplexityEvaluator(
            PerplexityConfig(
                compute_target_ranking=True, target_top_k=(1, 5)
            )
        ).evaluate(logits, LogitsAlignment.CAUSAL, input_ids=ids)

        assert result.target_top1_accuracy == pytest.approx(1.0)
        assert result.target_topk_accuracy[5] == pytest.approx(1.0)
        assert result.mean_target_rank == pytest.approx(1.0)

    def test_ranking_is_off_by_default(self):
        generator = torch.Generator().manual_seed(71)

        result = PerplexityEvaluator().evaluate(
            torch.randn(1, 4, 32, generator=generator),
            LogitsAlignment.CAUSAL,
            input_ids=torch.randint(0, 32, (1, 4), generator=generator),
        )

        assert result.target_top1_accuracy is None

    def test_high_nll_positions_are_listed_when_requested(self):
        accumulator = PerplexityAccumulator(
            PerplexityConfig(high_nll_threshold=5.0)
        )

        accumulator.update(
            torch.tensor([1.0, 9.0, 2.0, 7.0], dtype=torch.float64),
            document="d",
        )

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert len(result.high_nll_positions) == 2
        assert {item["position"] for item in result.high_nll_positions} == {
            1,
            3,
        }

    def test_the_listing_is_bounded(self):
        accumulator = PerplexityAccumulator(
            PerplexityConfig(high_nll_threshold=0.0, max_high_nll_listed=3)
        )

        accumulator.update(torch.ones(100, dtype=torch.float64))

        result = accumulator.finalize(100, "torch.float64", "cpu")

        assert len(result.high_nll_positions) == 3


class TestConfiguration:

    @pytest.mark.parametrize("size", [0, -1])
    def test_an_invalid_chunk_size_is_refused(self, size):
        with pytest.raises(ValueError, match="positive integer or None"):
            PerplexityConfig(chunk_size=size)

    def test_a_non_positive_top_k_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            PerplexityConfig(target_top_k=(0,))

    def test_a_negative_listing_bound_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            PerplexityConfig(max_high_nll_listed=-1)

    def test_a_sixteen_bit_accumulation_dtype_is_refused(self):
        with pytest.raises(ValueError, match="not supported"):
            PerplexityEvaluator(
                PerplexityConfig(accumulation_dtype=torch.float16)
            ).evaluate(
                torch.randn(1, 3, 8),
                LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 3, dtype=torch.long),
            )


class TestBackends:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_float32_on_every_device(self, device):
        generator = torch.Generator().manual_seed(81)

        logits = torch.randn(1, 6, 64, generator=generator).to(device)
        ids = torch.randint(0, 64, (1, 6), generator=generator).to(device)

        result = PerplexityEvaluator().evaluate(
            logits, LogitsAlignment.CAUSAL, input_ids=ids
        )

        assert result.device.startswith(device.type)
        assert math.isfinite(result.mean_nll)

    @pytest.mark.parametrize(
        "device", FLOAT64_DEVICES, ids=FLOAT64_DEVICE_IDS
    )
    def test_float64_where_supported(self, device):
        logits = torch.randn(1, 4, 32, dtype=torch.float64).to(device)
        ids = torch.randint(0, 32, (1, 4)).to(device)

        result = PerplexityEvaluator().evaluate(
            logits, LogitsAlignment.CAUSAL, input_ids=ids
        )

        assert result.metric_dtype == "torch.float64"

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
    )
    def test_sixteen_bit_inputs_are_promoted(self, device, dtype):
        generator = torch.Generator().manual_seed(82)

        logits = (
            torch.randn(1, 5, 64, generator=generator).to(dtype).to(device)
        )
        ids = torch.randint(0, 64, (1, 5), generator=generator).to(device)

        result = PerplexityEvaluator().evaluate(
            logits, LogitsAlignment.CAUSAL, input_ids=ids
        )

        assert result.metric_dtype == "torch.float32"

    def test_cpu_and_mps_agree(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        generator = torch.Generator().manual_seed(83)

        logits = torch.randn(2, 8, 256, generator=generator)
        ids = torch.randint(0, 256, (2, 8), generator=generator)

        on_cpu = PerplexityEvaluator().evaluate(
            logits, LogitsAlignment.CAUSAL, input_ids=ids
        )

        on_mps = PerplexityEvaluator().evaluate(
            logits.to("mps"), LogitsAlignment.CAUSAL, input_ids=ids.to("mps")
        )

        assert on_mps.mean_nll == pytest.approx(on_cpu.mean_nll, rel=1e-5)
        assert on_mps.valid_tokens == on_cpu.valid_tokens

    def test_nonfinite_logits_at_scored_positions_are_refused(self):
        logits = torch.randn(1, 4, 16)
        logits[0, 1, 0] = float("inf")

        with pytest.raises(ValueError, match="refused rather than masked"):
            PerplexityEvaluator().evaluate(
                logits,
                LogitsAlignment.CAUSAL,
                input_ids=torch.zeros(1, 4, dtype=torch.long),
            )

    def test_nonfinite_logits_at_excluded_positions_are_ignored(self):
        logits = torch.randn(1, 4, 16)
        logits[0, 3, :] = float("nan")

        result = PerplexityEvaluator().evaluate(
            logits,
            LogitsAlignment.CAUSAL,
            input_ids=torch.zeros(1, 4, dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
        )

        assert result.valid_tokens == 2
