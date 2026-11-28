"""Coverage for analysis.error_metrics.

The worked examples from the specification are checked against hand-computed
values, and the geometric cases (opposite, orthogonal, same-direction) pin the
cosine similarity.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization.analysis.error_metrics import (
    ErrorMetrics,
)

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


# ---------------------------------------------------------------------------
# The specification's worked examples
# ---------------------------------------------------------------------------

class TestWorkedExamples:

    @pytest.fixture
    def first_example(self):
        return (
            torch.tensor([0.2, 0.4, 0.6, 0.8]),
            torch.tensor([0.1, 0.5, 0.4, 1.0]),
        )

    def test_first_example_mean_absolute_error(self, first_example):
        metrics = ErrorMetrics.compute(*first_example)
        assert metrics.mean_absolute_error == pytest.approx(0.15)

    def test_first_example_max_absolute_error(self, first_example):
        metrics = ErrorMetrics.compute(*first_example)
        assert metrics.max_absolute_error == pytest.approx(0.20)

    def test_first_example_mean_squared_error(self, first_example):
        metrics = ErrorMetrics.compute(*first_example)
        assert metrics.mean_squared_error == pytest.approx(0.025)

    def test_first_example_root_mean_squared_error(self, first_example):
        metrics = ErrorMetrics.compute(*first_example)
        assert metrics.root_mean_squared_error == pytest.approx(math.sqrt(0.025))

    @pytest.fixture
    def second_example(self):
        return torch.tensor([3.0, 4.0]), torch.tensor([6.0, 8.0])

    def test_second_example_absolute_errors(self, second_example):
        metrics = ErrorMetrics.compute(*second_example)
        assert metrics.mean_absolute_error == pytest.approx(3.5)
        assert metrics.max_absolute_error == pytest.approx(4.0)

    def test_second_example_squared_errors(self, second_example):
        metrics = ErrorMetrics.compute(*second_example)
        assert metrics.mean_squared_error == pytest.approx(12.5)
        assert metrics.root_mean_squared_error == pytest.approx(math.sqrt(12.5))

    def test_second_example_relative_l2(self, second_example):
        """||(-3, -4)|| / ||(3, 4)|| = 5 / 5."""
        metrics = ErrorMetrics.compute(*second_example)
        assert metrics.relative_l2_error == pytest.approx(1.0)
        assert metrics.relative_l2_error_percentage == pytest.approx(100.0)

    def test_second_example_cosine_similarity(self, second_example):
        """Doubling a vector does not rotate it."""
        metrics = ErrorMetrics.compute(*second_example)
        assert metrics.cosine_similarity == pytest.approx(1.0)

    def test_the_element_count_is_reported(self, first_example):
        assert ErrorMetrics.compute(*first_example).number_of_elements == 4


# ---------------------------------------------------------------------------
# Perfect and near-perfect reconstruction
# ---------------------------------------------------------------------------

class TestPerfectReconstruction:

    def test_identical_tensors_have_no_error(self):
        weights = torch.randn(4, 8)
        metrics = ErrorMetrics.compute(weights, weights.clone())

        assert metrics.mean_absolute_error == 0.0
        assert metrics.max_absolute_error == 0.0
        assert metrics.mean_squared_error == 0.0
        assert metrics.root_mean_squared_error == 0.0
        assert metrics.relative_l2_error == 0.0
        assert metrics.relative_l2_error_percentage == 0.0
        assert metrics.cosine_similarity == pytest.approx(1.0)

    def test_the_same_object_compared_with_itself(self):
        weights = torch.randn(16)
        assert ErrorMetrics.compute(weights, weights).is_exact is True

    def test_is_exact_is_false_when_anything_differs(self):
        original = torch.ones(8)
        reconstructed = original.clone()
        reconstructed[3] += 1e-6
        assert ErrorMetrics.compute(original, reconstructed).is_exact is False

    def test_the_inputs_are_not_modified(self):
        original = torch.randn(4, 4)
        reconstructed = torch.randn(4, 4)
        before = (original.clone(), reconstructed.clone())

        ErrorMetrics.compute(original, reconstructed)

        assert torch.equal(original, before[0])
        assert torch.equal(reconstructed, before[1])


# ---------------------------------------------------------------------------
# Signs and shapes
# ---------------------------------------------------------------------------

class TestSignsAndShapes:

    def test_the_error_direction_does_not_matter(self):
        """Over- and under-estimating by the same amount cost the same."""
        original = torch.tensor([1.0, 1.0])
        over = ErrorMetrics.compute(original, torch.tensor([1.5, 1.5]))
        under = ErrorMetrics.compute(original, torch.tensor([0.5, 0.5]))

        assert over.mean_absolute_error == pytest.approx(
            under.mean_absolute_error
        )
        assert over.mean_squared_error == pytest.approx(under.mean_squared_error)

    def test_mixed_error_signs(self):
        original = torch.tensor([1.0, 1.0, 1.0, 1.0])
        reconstructed = torch.tensor([2.0, 0.0, 1.5, 0.5])
        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.75)
        assert metrics.max_absolute_error == pytest.approx(1.0)
        assert metrics.mean_squared_error == pytest.approx(0.625)

    def test_negative_valued_tensors(self):
        original = torch.tensor([-3.0, -4.0])
        reconstructed = torch.tensor([-6.0, -8.0])
        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(3.5)
        assert metrics.relative_l2_error == pytest.approx(1.0)
        assert metrics.cosine_similarity == pytest.approx(1.0)

    def test_a_single_element_tensor(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([2.0]), torch.tensor([3.0])
        )
        assert metrics.mean_absolute_error == pytest.approx(1.0)
        assert metrics.max_absolute_error == pytest.approx(1.0)
        assert metrics.mean_squared_error == pytest.approx(1.0)
        assert metrics.relative_l2_error == pytest.approx(0.5)
        assert metrics.cosine_similarity == pytest.approx(1.0)
        assert metrics.number_of_elements == 1

    def test_a_scalar_tensor(self):
        metrics = ErrorMetrics.compute(torch.tensor(2.0), torch.tensor(3.0))
        assert metrics.mean_absolute_error == pytest.approx(1.0)
        assert metrics.number_of_elements == 1

    @pytest.mark.parametrize(
        "shape", [(6,), (2, 3), (2, 3, 4), (2, 3, 4, 5), (1, 1, 1)]
    )
    def test_any_dimensionality_is_treated_as_one_vector(self, shape):
        torch.manual_seed(0)
        original = torch.randn(shape)
        reconstructed = original + 0.1

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.number_of_elements == original.numel()
        assert metrics.mean_absolute_error == pytest.approx(0.1, rel=1e-5)

    def test_shape_does_not_change_the_result(self):
        """The metrics are global, so a reshape must not move them."""
        torch.manual_seed(0)
        flat = torch.randn(24)
        error = torch.randn(24) * 0.01

        as_flat = ErrorMetrics.compute(flat, flat + error)
        as_cube = ErrorMetrics.compute(
            flat.reshape(2, 3, 4), (flat + error).reshape(2, 3, 4)
        )

        assert as_flat.mean_absolute_error == pytest.approx(
            as_cube.mean_absolute_error
        )
        assert as_flat.relative_l2_error == pytest.approx(
            as_cube.relative_l2_error
        )


# ---------------------------------------------------------------------------
# Cosine similarity geometry
# ---------------------------------------------------------------------------

class TestCosineSimilarity:

    def test_same_direction_different_magnitude(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([1.0, 2.0, 3.0]), torch.tensor([10.0, 20.0, 30.0])
        )
        assert metrics.cosine_similarity == pytest.approx(1.0)

    def test_opposite_vectors(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([1.0, 2.0]), torch.tensor([-1.0, -2.0])
        )
        assert metrics.cosine_similarity == pytest.approx(-1.0)

    def test_orthogonal_vectors(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
        )
        assert metrics.cosine_similarity == pytest.approx(0.0)

    def test_a_forty_five_degree_angle(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])
        )
        assert metrics.cosine_similarity == pytest.approx(
            1 / math.sqrt(2), rel=1e-6
        )

    def test_the_result_is_clamped_to_the_valid_range(self):
        """Rounding must never report a similarity outside [-1, 1]."""
        torch.manual_seed(0)
        for _ in range(20):
            weights = torch.randn(1000)
            metrics = ErrorMetrics.compute(weights, weights * 3.0)
            assert -1.0 <= metrics.cosine_similarity <= 1.0

    def test_undefined_when_the_reconstruction_is_zero(self):
        metrics = ErrorMetrics.compute(
            torch.tensor([1.0, 2.0]), torch.zeros(2)
        )
        assert metrics.cosine_similarity is None
        assert metrics.cosine_similarity_is_defined is False

    def test_undefined_when_the_original_is_zero(self):
        metrics = ErrorMetrics.compute(
            torch.zeros(2), torch.tensor([1.0, 2.0])
        )
        assert metrics.cosine_similarity is None

    def test_undefined_rather_than_zero(self):
        """Reporting 0.0 would read as orthogonal, which is a different
        statement from having no direction at all."""
        metrics = ErrorMetrics.compute(torch.zeros(4), torch.zeros(4))
        assert metrics.cosine_similarity is None
        assert metrics.cosine_similarity != 0.0

    def test_defined_for_an_ordinary_comparison(self):
        metrics = ErrorMetrics.compute(torch.randn(16), torch.randn(16))
        assert metrics.cosine_similarity_is_defined is True


# ---------------------------------------------------------------------------
# Zero-vector policy
# ---------------------------------------------------------------------------

class TestZeroVectorPolicy:

    def test_both_zero_gives_no_error(self):
        metrics = ErrorMetrics.compute(torch.zeros(8), torch.zeros(8))

        assert metrics.mean_absolute_error == 0.0
        assert metrics.max_absolute_error == 0.0
        assert metrics.mean_squared_error == 0.0
        assert metrics.root_mean_squared_error == 0.0
        assert metrics.relative_l2_error == 0.0
        assert metrics.relative_l2_error_percentage == 0.0

    def test_a_zero_original_with_a_nonzero_reconstruction_is_infinite(self):
        """Any error is infinitely large relative to nothing."""
        metrics = ErrorMetrics.compute(torch.zeros(4), torch.ones(4))

        assert metrics.relative_l2_error == float("inf")
        assert metrics.relative_l2_error_percentage == float("inf")
        assert metrics.mean_absolute_error == pytest.approx(1.0)

    def test_a_zero_reconstruction_of_a_nonzero_original_is_total_error(self):
        metrics = ErrorMetrics.compute(torch.ones(4), torch.zeros(4))
        assert metrics.relative_l2_error == pytest.approx(1.0)
        assert metrics.relative_l2_error_percentage == pytest.approx(100.0)

    def test_a_single_zero_element_does_not_trigger_the_policy(self):
        original = torch.tensor([0.0, 1.0])
        metrics = ErrorMetrics.compute(original, torch.tensor([0.0, 1.1]))
        assert math.isfinite(metrics.relative_l2_error)


# ---------------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------------

class TestNumericalStability:

    def test_very_large_values_do_not_overflow_the_ratio_metrics(self):
        """Squaring 3e38 in float32 would be infinite; the scaled form is
        not, and the ratios stay exact."""
        original = torch.full((16,), 3.0e38)
        reconstructed = original * 0.5

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.relative_l2_error == pytest.approx(0.5)
        assert metrics.cosine_similarity == pytest.approx(1.0)
        assert math.isfinite(metrics.mean_absolute_error)

    def test_a_genuinely_unrepresentable_mse_is_infinite_not_wrong(self):
        """The true MSE of 3e38 errors exceeds float32, so infinity is the
        honest answer rather than a silently wrapped number."""
        original = torch.full((4,), 3.0e38)
        metrics = ErrorMetrics.compute(original, torch.zeros(4))
        assert metrics.mean_squared_error == float("inf")
        assert metrics.relative_l2_error == pytest.approx(1.0)

    def test_very_small_values_do_not_underflow_to_zero_error(self):
        original = torch.full((16,), 1e-30)
        reconstructed = original * 0.5

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.relative_l2_error == pytest.approx(0.5)
        assert metrics.cosine_similarity == pytest.approx(1.0)
        assert metrics.mean_absolute_error > 0

    def test_subnormal_values(self):
        original = torch.full((8,), 1e-44)
        metrics = ErrorMetrics.compute(original, original * 2)
        assert metrics.relative_l2_error == pytest.approx(1.0, rel=1e-3)

    def test_a_wide_dynamic_range_in_one_tensor(self):
        original = torch.tensor([1e-20, 1.0, 1e20])
        metrics = ErrorMetrics.compute(original, original * 1.5)
        assert metrics.relative_l2_error == pytest.approx(0.5, rel=1e-5)

    def test_many_elements_accumulate_without_drift(self):
        original = torch.full((1_000_000,), 1.0)
        metrics = ErrorMetrics.compute(original, original + 0.5)
        assert metrics.mean_absolute_error == pytest.approx(0.5, rel=1e-6)
        assert metrics.mean_squared_error == pytest.approx(0.25, rel=1e-6)


# ---------------------------------------------------------------------------
# Dtypes
# ---------------------------------------------------------------------------

class TestDtypes:

    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
    )
    def test_every_float_dtype_is_accepted(self, dtype):
        original = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=dtype)
        reconstructed = torch.tensor([0.1, 0.5, 0.4, 1.0], dtype=dtype)

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.15, rel=1e-2)
        assert metrics.max_absolute_error == pytest.approx(0.20, rel=1e-2)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_narrow_dtypes_are_promoted_before_arithmetic(self, dtype):
        """Accumulating a million terms in float16 would saturate; the
        promoted computation does not."""
        original = torch.full((100_000,), 1.0, dtype=dtype)
        metrics = ErrorMetrics.compute(original, original + 0.5)
        assert metrics.mean_absolute_error == pytest.approx(0.5, rel=1e-2)

    def test_float64_precision_is_preserved_on_cpu(self):
        original = torch.tensor([1.0, 1.0 + 1e-12], dtype=torch.float64)
        reconstructed = torch.tensor([1.0, 1.0], dtype=torch.float64)

        metrics = ErrorMetrics.compute(original, reconstructed)

        # float32 could not resolve a 1e-12 difference at all.
        assert metrics.max_absolute_error == pytest.approx(1e-12, rel=1e-6)

    def test_mixed_input_dtypes_are_promoted_to_the_wider_one(self):
        original = torch.tensor([0.2, 0.4], dtype=torch.float16)
        reconstructed = torch.tensor([0.1, 0.5], dtype=torch.float32)

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert math.isfinite(metrics.mean_absolute_error)
        assert metrics.number_of_elements == 2

    def test_mixed_narrow_dtypes(self):
        original = torch.ones(8, dtype=torch.float16)
        reconstructed = torch.full((8,), 1.5, dtype=torch.bfloat16)
        metrics = ErrorMetrics.compute(original, reconstructed)
        assert metrics.mean_absolute_error == pytest.approx(0.5, rel=1e-2)

    @pytest.mark.parametrize(
        "dtype, expected",
        [
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ],
    )
    def test_the_compute_dtype_choice(self, dtype, expected):
        tensor = torch.ones(2, dtype=dtype)
        assert ErrorMetrics._compute_dtype(tensor, tensor) is expected

    def test_a_float32_tensor_on_mps_stays_float32(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        on_mps = torch.ones(2, device="mps")
        assert ErrorMetrics._compute_dtype(on_mps, on_mps) is torch.float32

    def test_float64_falls_back_to_float32_on_mps(self):
        """MPS has no float64, so the analysis runs in float32 there rather
        than failing. A real float64 MPS tensor cannot be constructed to
        express this, so the policy function is exercised directly."""

        class OnDevice:
            def __init__(self, dtype, device_type):
                self.dtype = dtype
                self.device = SimpleNamespace(type=device_type)

        wide_on_mps = OnDevice(torch.float64, "mps")
        assert ErrorMetrics._compute_dtype(wide_on_mps, wide_on_mps) is (
            torch.float32
        )

        wide_on_cpu = OnDevice(torch.float64, "cpu")
        assert ErrorMetrics._compute_dtype(wide_on_cpu, wide_on_cpu) is (
            torch.float64
        )

    def test_an_integer_input_is_promoted_to_float(self):
        original = torch.tensor([3, 4], dtype=torch.int32)
        reconstructed = torch.tensor([6, 8], dtype=torch.int32)
        metrics = ErrorMetrics.compute(original, reconstructed)
        assert metrics.mean_absolute_error == pytest.approx(3.5)
        assert metrics.cosine_similarity == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

class TestLayout:

    def test_a_noncontiguous_original(self):
        base = torch.randn(8, 6)
        original = base.t()
        assert not original.is_contiguous()

        metrics = ErrorMetrics.compute(original, original + 0.25)

        assert metrics.mean_absolute_error == pytest.approx(0.25, rel=1e-5)
        assert metrics.number_of_elements == 48

    def test_a_noncontiguous_reconstruction(self):
        original = torch.randn(6, 8)
        reconstructed = (original.t().contiguous() + 0.25).t()
        assert not reconstructed.is_contiguous()

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.25, rel=1e-5)

    def test_a_strided_slice(self):
        base = torch.randn(8, 12)
        original = base[:, ::2]
        assert not original.is_contiguous()
        metrics = ErrorMetrics.compute(original, original.clone())
        assert metrics.is_exact is True

    def test_an_expanded_view(self):
        original = torch.randn(1, 6).expand(4, 6)
        metrics = ErrorMetrics.compute(original, original + 0.5)
        assert metrics.number_of_elements == 24
        assert metrics.mean_absolute_error == pytest.approx(0.5, rel=1e-5)

    def test_layout_does_not_change_the_result(self):
        base = torch.randn(8, 6)
        error = torch.randn(8, 6) * 0.01

        contiguous = ErrorMetrics.compute(base, base + error)
        transposed = ErrorMetrics.compute(base.t(), (base + error).t())

        assert contiguous.mean_absolute_error == pytest.approx(
            transposed.mean_absolute_error
        )
        assert contiguous.relative_l2_error == pytest.approx(
            transposed.relative_l2_error
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:

    @pytest.mark.parametrize(
        "value", [1.0, [1.0, 2.0], "tensor", None, (1, 2)]
    )
    def test_a_non_tensor_original_is_refused(self, value):
        with pytest.raises(TypeError, match="original must be a torch.Tensor"):
            ErrorMetrics.compute(value, torch.ones(2))

    @pytest.mark.parametrize("value", [1.0, [1.0, 2.0], None])
    def test_a_non_tensor_reconstruction_is_refused(self, value):
        with pytest.raises(
            TypeError, match="reconstructed must be a torch.Tensor"
        ):
            ErrorMetrics.compute(torch.ones(2), value)

    @pytest.mark.parametrize(
        "first, second",
        [
            ((4,), (5,)),
            ((2, 3), (3, 2)),
            ((4,), (2, 2)),
            ((1,), (1, 1)),
        ],
    )
    def test_mismatched_shapes_are_refused(self, first, second):
        with pytest.raises(ValueError, match="Shape mismatch"):
            ErrorMetrics.compute(torch.ones(first), torch.ones(second))

    def test_the_shape_mismatch_message_names_both_shapes(self):
        with pytest.raises(ValueError) as exc:
            ErrorMetrics.compute(torch.ones(2, 3), torch.ones(3, 2))
        assert "(2, 3)" in str(exc.value)
        assert "(3, 2)" in str(exc.value)

    @pytest.mark.parametrize(
        "empty", [torch.empty(0), torch.zeros(0, 4), torch.empty(3, 0)]
    )
    def test_an_empty_tensor_is_refused(self, empty):
        with pytest.raises(ValueError, match="empty tensor"):
            ErrorMetrics.compute(empty, empty.clone())

    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), float("-inf")]
    )
    def test_a_nonfinite_original_is_refused(self, value):
        original = torch.ones(4)
        original[2] = value
        with pytest.raises(ValueError, match="original contains NaN or infinity"):
            ErrorMetrics.compute(original, torch.ones(4))

    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), float("-inf")]
    )
    def test_a_nonfinite_reconstruction_is_refused(self, value):
        reconstructed = torch.ones(4)
        reconstructed[1] = value
        with pytest.raises(
            ValueError, match="reconstructed contains NaN or infinity"
        ):
            ErrorMetrics.compute(torch.ones(4), reconstructed)

    def test_a_device_mismatch_is_refused_rather_than_transferred(self):
        """Moving a tensor between devices is the caller's decision."""
        if not DEVICES[1:]:
            pytest.skip("needs a second device")

        original = torch.ones(4)
        reconstructed = torch.ones(4, device=DEVICES[1])

        with pytest.raises(ValueError, match="Device mismatch"):
            ErrorMetrics.compute(original, reconstructed)

    def test_the_device_message_suggests_an_explicit_move(self):
        if not DEVICES[1:]:
            pytest.skip("needs a second device")

        with pytest.raises(ValueError) as exc:
            ErrorMetrics.compute(
                torch.ones(4), torch.ones(4, device=DEVICES[1])
            )
        assert "explicitly" in str(exc.value)


# ---------------------------------------------------------------------------
# Immutability and devices
# ---------------------------------------------------------------------------

class TestStructure:

    def test_the_result_is_immutable(self):
        metrics = ErrorMetrics.compute(torch.ones(4), torch.zeros(4))
        with pytest.raises(Exception):
            metrics.mean_absolute_error = 0.0

    def test_every_value_is_a_plain_float(self):
        metrics = ErrorMetrics.compute(torch.randn(8), torch.randn(8))
        for name in (
            "mean_absolute_error",
            "max_absolute_error",
            "mean_squared_error",
            "root_mean_squared_error",
            "relative_l2_error",
            "relative_l2_error_percentage",
        ):
            assert isinstance(getattr(metrics, name), float), name
        assert isinstance(metrics.cosine_similarity, float)
        assert isinstance(metrics.number_of_elements, int)

    def test_rmse_is_always_the_root_of_mse(self):
        torch.manual_seed(0)
        for _ in range(10):
            metrics = ErrorMetrics.compute(torch.randn(64), torch.randn(64))
            assert metrics.root_mean_squared_error == pytest.approx(
                math.sqrt(metrics.mean_squared_error)
            )

    def test_the_percentage_is_always_a_hundred_times_the_ratio(self):
        torch.manual_seed(0)
        for _ in range(10):
            metrics = ErrorMetrics.compute(torch.randn(64), torch.randn(64))
            assert metrics.relative_l2_error_percentage == pytest.approx(
                metrics.relative_l2_error * 100
            )

    def test_max_error_is_never_below_mean_error(self):
        torch.manual_seed(0)
        for _ in range(10):
            metrics = ErrorMetrics.compute(torch.randn(64), torch.randn(64))
            assert metrics.max_absolute_error >= metrics.mean_absolute_error

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_analysis_runs_on_every_device(self, device):
        torch.manual_seed(0)
        original = torch.randn(32, 16, device=device)
        reconstructed = original + 0.1

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.1, rel=1e-4)
        assert metrics.cosine_similarity is not None
        assert metrics.number_of_elements == 512

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_worked_example_agrees_across_devices(self, device):
        original = torch.tensor([0.2, 0.4, 0.6, 0.8], device=device)
        reconstructed = torch.tensor([0.1, 0.5, 0.4, 1.0], device=device)

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.15, rel=1e-5)
        assert metrics.mean_squared_error == pytest.approx(0.025, rel=1e-5)

    def test_no_gradient_is_tracked(self):
        original = torch.randn(8, requires_grad=True)
        reconstructed = original.detach() + 0.1

        metrics = ErrorMetrics.compute(original, reconstructed)

        assert metrics.mean_absolute_error == pytest.approx(0.1, rel=1e-5)
