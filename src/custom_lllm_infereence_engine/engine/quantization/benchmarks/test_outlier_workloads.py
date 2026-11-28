"""Coverage for the outlier workload generators and the error split."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.analysis import ErrorMetrics
from custom_lllm_infereence_engine.engine.quantization.benchmarks.outlier_workloads import (
    DEFAULT_SEED,
    OutlierErrorBreakdown,
    OutlierPlacement,
    OutlierSpec,
    WeightDistribution,
    analyse_outliers,
    build_workload,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

SHAPE = (64, 128)

MULTIPLIERS = (2.0, 5.0, 10.0, 50.0, 100.0)
PERCENTAGES = (0.0, 0.1, 1.0, 5.0)


class TestSpec:

    def test_defaults_are_a_clean_normal_tensor(self):
        spec = OutlierSpec()
        assert spec.distribution is WeightDistribution.NORMAL
        assert spec.magnitude_multiplier == 1.0
        assert spec.outlier_percentage == 0.0
        assert spec.placement is OutlierPlacement.RANDOM
        assert spec.seed == DEFAULT_SEED
        assert spec.has_outliers is False

    def test_strings_are_coerced_to_enums(self):
        spec = OutlierSpec(distribution="uniform", placement="channel")
        assert spec.distribution is WeightDistribution.UNIFORM
        assert spec.placement is OutlierPlacement.CHANNEL

    @pytest.mark.parametrize("multiplier", [0, -1, -10.0])
    def test_a_non_positive_multiplier_is_refused(self, multiplier):
        with pytest.raises(ValueError, match="magnitude_multiplier"):
            OutlierSpec(magnitude_multiplier=multiplier)

    @pytest.mark.parametrize("percentage", [-1, 101, 200])
    def test_an_out_of_range_percentage_is_refused(self, percentage):
        with pytest.raises(ValueError, match="outlier_percentage"):
            OutlierSpec(outlier_percentage=percentage)

    def test_the_label_describes_the_workload(self):
        spec = OutlierSpec(magnitude_multiplier=10, outlier_percentage=1.0)
        assert spec.label == "normal/x10/1%/random"

    def test_a_multiplier_without_a_percentage_has_no_outliers(self):
        assert OutlierSpec(magnitude_multiplier=50).has_outliers is False

    def test_the_spec_is_immutable(self):
        with pytest.raises(Exception):
            OutlierSpec().seed = 1


class TestReproducibility:

    def test_the_same_spec_gives_the_same_tensor(self):
        spec = OutlierSpec(magnitude_multiplier=10, outlier_percentage=1.0)
        first = build_workload(spec, SHAPE)
        second = build_workload(spec, SHAPE)

        assert torch.equal(first.weights, second.weights)
        assert torch.equal(first.outlier_mask, second.outlier_mask)

    def test_a_different_seed_gives_a_different_tensor(self):
        base = OutlierSpec(seed=1)
        other = OutlierSpec(seed=2)
        assert not torch.equal(
            build_workload(base, SHAPE).weights,
            build_workload(other, SHAPE).weights,
        )

    def test_the_global_random_state_does_not_affect_it(self):
        """A seeded generator, so an unrelated draw cannot shift the tensor."""
        spec = OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=5)

        first = build_workload(spec, SHAPE)
        torch.randn(1000)
        second = build_workload(spec, SHAPE)

        assert torch.equal(first.weights, second.weights)

    @pytest.mark.parametrize("distribution", list(WeightDistribution))
    def test_every_distribution_is_reproducible(self, distribution):
        spec = OutlierSpec(distribution=distribution)
        assert torch.equal(
            build_workload(spec, SHAPE).weights,
            build_workload(spec, SHAPE).weights,
        )


class TestDistributions:

    def test_normal_weights_are_centred(self):
        workload = build_workload(
            OutlierSpec(distribution=WeightDistribution.NORMAL), (256, 256)
        )
        assert abs(workload.statistics()["mean"]) < 0.02

    def test_uniform_weights_fill_a_bounded_range(self):
        workload = build_workload(
            OutlierSpec(distribution=WeightDistribution.UNIFORM), (256, 256)
        )
        statistics = workload.statistics()
        assert -1.0 <= statistics["minimum"] < -0.9
        assert 0.9 < statistics["maximum"] <= 1.0

    def test_heavy_tails_reach_further_than_a_normal(self):
        normal = build_workload(
            OutlierSpec(distribution=WeightDistribution.NORMAL), (256, 256)
        )
        heavy = build_workload(
            OutlierSpec(distribution=WeightDistribution.HEAVY_TAILED),
            (256, 256),
        )
        assert (
            heavy.statistics()["absolute_maximum"]
            > normal.statistics()["absolute_maximum"] * 2
        )

    def test_every_distribution_is_finite(self):
        for distribution in WeightDistribution:
            workload = build_workload(
                OutlierSpec(distribution=distribution), SHAPE
            )
            assert torch.isfinite(workload.weights).all()


class TestOutlierPlacement:

    @pytest.mark.parametrize("percentage", PERCENTAGES)
    def test_the_requested_fraction_is_marked(self, percentage):
        spec = OutlierSpec(
            outlier_percentage=percentage, magnitude_multiplier=10
        )
        workload = build_workload(spec, SHAPE)

        total = workload.weights.numel()

        if percentage == 0:
            assert workload.outlier_count == 0
        else:
            expected = max(1, round(total * percentage / 100))
            assert workload.outlier_count == expected

    @pytest.mark.parametrize("multiplier", MULTIPLIERS)
    def test_the_marked_elements_are_amplified(self, multiplier):
        spec = OutlierSpec(
            magnitude_multiplier=multiplier, outlier_percentage=1.0
        )
        workload = build_workload(spec, SHAPE)

        flat = workload.weights.reshape(-1)
        mask = workload.outlier_mask.reshape(-1)

        clean = build_workload(
            OutlierSpec(outlier_percentage=0.0), SHAPE
        ).weights.reshape(-1)

        assert torch.allclose(flat[mask], clean[mask] * multiplier, atol=1e-5)
        assert torch.allclose(flat[~mask], clean[~mask])

    def test_clustered_placement_puts_them_first(self):
        spec = OutlierSpec(
            placement=OutlierPlacement.CLUSTERED,
            outlier_percentage=1.0,
            magnitude_multiplier=10,
        )
        workload = build_workload(spec, SHAPE)
        flat = workload.outlier_mask.reshape(-1)

        assert bool(flat[0])
        assert not bool(flat[-1])

    def test_channel_placement_marks_whole_rows(self):
        spec = OutlierSpec(
            placement=OutlierPlacement.CHANNEL,
            outlier_percentage=5.0,
            magnitude_multiplier=10,
        )
        workload = build_workload(spec, SHAPE)

        per_row = workload.outlier_mask.sum(dim=1)

        # Every marked row is marked entirely.
        for count in per_row.tolist():
            assert count in (0, SHAPE[1])

    def test_channel_placement_on_a_vector_falls_back_to_a_prefix(self):
        spec = OutlierSpec(
            placement=OutlierPlacement.CHANNEL,
            outlier_percentage=10.0,
            magnitude_multiplier=10,
        )
        workload = build_workload(spec, (100,))
        assert workload.outlier_count == 10

    def test_a_tiny_percentage_still_marks_one_element(self):
        spec = OutlierSpec(
            outlier_percentage=0.0001, magnitude_multiplier=10
        )
        workload = build_workload(spec, (10, 10))
        assert workload.outlier_count == 1

    def test_the_counts_add_up(self):
        spec = OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=10)
        workload = build_workload(spec, SHAPE)
        assert (
            workload.outlier_count + workload.non_outlier_count
            == workload.weights.numel()
        )


class TestDescription:

    def test_the_percentiles_are_ordered(self):
        workload = build_workload(OutlierSpec(), (128, 128))
        percentiles = workload.percentiles()
        values = [percentiles[key] for key in percentiles]
        assert values == sorted(values)

    def test_the_statistics_are_reported(self):
        workload = build_workload(OutlierSpec(), (64, 64))
        statistics = workload.statistics()
        for key in (
            "minimum",
            "maximum",
            "mean",
            "standard_deviation",
            "absolute_maximum",
        ):
            assert key in statistics

    def test_a_single_element_has_no_deviation(self):
        workload = build_workload(OutlierSpec(), (1,))
        assert workload.statistics()["standard_deviation"] == 0.0

    def test_the_workload_can_be_placed_on_a_device(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs an accelerator")

        device = torch.device("mps")
        workload = build_workload(OutlierSpec(), SHAPE, device)
        assert workload.weights.device.type == "mps"
        assert workload.outlier_mask.device.type == "mps"


class TestErrorSplit:

    def quantized(self, weights, granularity, group_size=32):
        config = (
            QuantizationConfig(granularity=granularity, group_size=group_size)
            if granularity is QuantizationGranularity.PER_GROUP
            else QuantizationConfig(granularity=granularity)
        )
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, config)
        return quantizer.dequantize(quantizer.quantize(weights))

    def test_the_overall_metrics_match_the_shared_analyzer(self):
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=10), SHAPE
        )
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )

        breakdown = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        )
        direct = ErrorMetrics.compute(workload.weights, reconstructed)

        assert breakdown.overall.mean_absolute_error == pytest.approx(
            direct.mean_absolute_error
        )

    def test_both_subsets_are_reported_when_outliers_exist(self):
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=50), SHAPE
        )
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )

        breakdown = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        )

        assert breakdown.outlier is not None
        assert breakdown.non_outlier is not None
        assert (
            breakdown.outlier.number_of_elements == workload.outlier_count
        )
        assert (
            breakdown.non_outlier.number_of_elements
            == workload.non_outlier_count
        )

    def test_a_clean_tensor_has_no_outlier_subset(self):
        workload = build_workload(OutlierSpec(), SHAPE)
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )

        breakdown = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        )

        assert breakdown.outlier is None
        assert breakdown.non_outlier is not None

    def test_the_overall_figure_can_hide_destroyed_weights(self):
        """The reason the split exists: one enormous weight dominates the
        norm, so overall relative L2 understates what happened to the rest."""
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=100),
            (128, 256),
        )
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )

        breakdown = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        )

        assert (
            breakdown.non_outlier.relative_l2_error_percentage
            > breakdown.overall.relative_l2_error_percentage
        )
        assert (
            breakdown.outlier.relative_l2_error_percentage
            < breakdown.overall.relative_l2_error_percentage
        )

    def test_finer_scaling_rescues_the_ordinary_weights(self):
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=50),
            (128, 256),
        )

        coarse = analyse_outliers(
            workload.weights,
            self.quantized(
                workload.weights, QuantizationGranularity.PER_TENSOR
            ),
            workload.outlier_mask,
        )
        fine = analyse_outliers(
            workload.weights,
            self.quantized(
                workload.weights, QuantizationGranularity.PER_GROUP, 32
            ),
            workload.outlier_mask,
        )

        assert (
            fine.non_outlier.relative_l2_error_percentage
            < coarse.non_outlier.relative_l2_error_percentage
        )
        assert fine.nonzero_collapsed_to_zero < coarse.nonzero_collapsed_to_zero

    def test_collapsed_weights_are_counted(self):
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=100),
            (64, 128),
        )
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )

        breakdown = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        )

        assert breakdown.nonzero_collapsed_to_zero > 0
        assert breakdown.reconstructed_zero_percentage > 0
        assert 0 <= breakdown.collapse_percentage <= 100

    def test_an_exact_reconstruction_collapses_nothing(self):
        weights = torch.randn(32, 32)
        mask = torch.zeros_like(weights, dtype=torch.bool)

        breakdown = analyse_outliers(weights, weights.clone(), mask)

        assert breakdown.nonzero_collapsed_to_zero == 0
        assert breakdown.collapse_percentage == 0.0
        assert breakdown.overall.is_exact

    def test_an_all_zero_original_reports_no_collapse(self):
        zeros = torch.zeros(16)
        breakdown = analyse_outliers(
            zeros, zeros.clone(), torch.zeros(16, dtype=torch.bool)
        )
        assert breakdown.original_zero_percentage == 100.0
        assert breakdown.collapse_percentage == 0.0

    def test_as_dict_exposes_both_subsets(self):
        workload = build_workload(
            OutlierSpec(outlier_percentage=1.0, magnitude_multiplier=10), SHAPE
        )
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )
        row = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        ).as_dict()

        for key in (
            "mae",
            "outlier_mae",
            "non_outlier_mae",
            "cosine_similarity",
            "collapse_percentage",
        ):
            assert key in row

    def test_as_dict_handles_a_missing_subset(self):
        workload = build_workload(OutlierSpec(), SHAPE)
        reconstructed = self.quantized(
            workload.weights, QuantizationGranularity.PER_TENSOR
        )
        row = analyse_outliers(
            workload.weights, reconstructed, workload.outlier_mask
        ).as_dict()

        assert row["outlier_mae"] is None
        assert row["non_outlier_mae"] is not None
