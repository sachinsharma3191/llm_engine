"""Q10.11.5: the stable probability utilities."""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import distributions
from tests.evaluation.conftest import (
    DEVICE_IDS,
    DEVICES,
    FLOAT64_DEVICE_IDS,
    FLOAT64_DEVICES,
)


class TestInputDtypes:

    @pytest.mark.parametrize(
        "dtype",
        [torch.float64, torch.float32, torch.float16, torch.bfloat16],
        ids=lambda dtype: str(dtype),
    )
    def test_supported_dtypes_are_accepted(self, dtype):
        distributions.validate_input_dtype(torch.zeros(4, dtype=dtype))

    @pytest.mark.parametrize(
        "dtype",
        [torch.int64, torch.int32, torch.int8, torch.bool, torch.uint8],
        ids=lambda dtype: str(dtype),
    )
    def test_non_float_dtypes_are_refused(self, dtype):
        """An integer logits tensor almost always means token ids."""

        with pytest.raises(ValueError, match="does not accept"):
            distributions.validate_input_dtype(torch.zeros(4, dtype=dtype))

    def test_a_non_tensor_is_refused(self):
        with pytest.raises(TypeError, match="must be a torch.Tensor"):
            distributions.validate_input_dtype([1.0, 2.0])


class TestMetricDtypeResolution:

    def test_float32_is_used_as_provided(self):
        resolution = distributions.resolve_metric_dtype(torch.zeros(4))

        assert resolution.metric_dtype is torch.float32
        assert resolution.policy is distributions.DtypePolicy.AS_PROVIDED

    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
    )
    def test_sixteen_bit_inputs_are_promoted(self, dtype):
        """A vocabulary-sized reduction in float16 overflows and loses
        significance, so promotion is mandatory rather than optional."""

        resolution = distributions.resolve_metric_dtype(
            torch.zeros(4, dtype=dtype)
        )

        assert resolution.metric_dtype is torch.float32
        assert resolution.policy is distributions.DtypePolicy.PROMOTED
        assert resolution.was_promoted is True
        assert "promoted" in resolution.note

    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16, torch.float32]
    )
    def test_promotion_is_lossless(self, dtype):
        """Every 16-bit value is exactly representable in float32."""

        values = torch.randn(256).to(dtype)

        promoted = distributions.to_metric_dtype(values, torch.float32)

        assert torch.equal(promoted.to(dtype), values)

    @pytest.mark.parametrize(
        "device", FLOAT64_DEVICES, ids=FLOAT64_DEVICE_IDS
    )
    def test_float64_is_preserved_where_supported(self, device):
        resolution = distributions.resolve_metric_dtype(
            torch.zeros(4, device=device), torch.float64
        )

        assert resolution.metric_dtype is torch.float64
        assert (
            resolution.policy
            is distributions.DtypePolicy.PRESERVED_FLOAT64
        )

    @pytest.mark.parametrize(
        "dtype",
        [torch.float16, torch.bfloat16],
        ids=["float16", "bfloat16"],
    )
    def test_a_sixteen_bit_metric_dtype_is_refused(self, dtype):
        with pytest.raises(ValueError, match="not supported"):
            distributions.resolve_metric_dtype(torch.zeros(4), dtype)

    def test_float64_on_a_device_without_it_is_refused(self):
        """Refused, not silently downgraded: a result labelled float64 that
        was computed in float32 is worse than an error."""

        if not torch.backends.mps.is_available():
            pytest.skip("needs a device without float64")

        with pytest.raises(ValueError, match="does not support float64"):
            distributions.resolve_metric_dtype(
                torch.zeros(4, device="mps"), torch.float64
            )

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_float64_support_matches_the_engine_probe(self, device):
        """The answer comes from PrecisionManager, not a hardcoded rule."""

        from custom_lllm_infereence_engine.engine.model.precision import (
            PrecisionManager,
            PrecisionType,
        )

        assert distributions.device_supports_float64(device) is (
            PrecisionManager.supports_conversion(device, PrecisionType.FP64)
        )


class TestStability:

    def test_log_softmax_stays_finite_where_the_naive_form_does_not(self):
        """The reason log(softmax(x)) is never used."""

        logits = torch.tensor([[0.0, -800.0, 800.0]])

        stable = distributions.log_softmax(logits, torch.float32)

        naive = torch.log(torch.softmax(logits, dim=-1))

        assert bool(torch.isfinite(stable).all())
        assert not bool(torch.isfinite(naive).all())

        # The correct value for the -800 entry is -1600, not -inf.
        assert stable[0, 1].item() == pytest.approx(-1600.0, abs=1e-3)

    def test_log_softmax_rows_sum_to_one_in_probability_space(self):
        logits = torch.randn(8, 512, dtype=torch.float64)

        total = distributions.log_softmax(logits).exp().sum(dim=-1)

        assert torch.allclose(
            total, torch.ones_like(total), atol=1e-12
        )

    @pytest.mark.parametrize("shift", [0.0, 1.0, 1e3, -1e3, 1e5])
    def test_softmax_is_invariant_to_a_constant_shift(self, shift):
        """Exact in float64, where the shifted input is itself exact."""

        logits = torch.randn(4, 256, dtype=torch.float64)

        base = distributions.log_softmax(logits)

        shifted = distributions.log_softmax(logits + shift)

        assert torch.allclose(base, shifted, atol=1e-9)

    def test_extremely_large_shifts_lose_precision_in_the_input(self):
        """Not a softmax instability: adding 1e12 to a float32 logit rounds
        the logit itself, and no downstream operation can recover it."""

        logits = torch.randn(4, 64)

        shifted = distributions.log_softmax(logits + 1e12, torch.float32)

        # The shifted input has collapsed to a constant, so the result is
        # uniform rather than wrong-by-a-little.
        assert torch.allclose(
            shifted, torch.full_like(shifted, -math.log(64)), atol=1e-4
        )

    def test_log_midpoint_is_the_log_of_the_mean(self):
        first = distributions.log_softmax(
            torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64)
        )
        second = distributions.log_softmax(
            torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)
        )

        midpoint = distributions.log_midpoint(first, second)

        expected = torch.log((first.exp() + second.exp()) / 2)

        assert torch.allclose(midpoint, expected, atol=1e-12)

    def test_log_midpoint_survives_underflow(self):
        """Where the naive form cannot: exp(-900) is zero in float64."""

        first = distributions.log_softmax(
            torch.tensor([[0.0, -900.0]], dtype=torch.float64)
        )
        second = distributions.log_softmax(
            torch.tensor([[-900.0, 0.0]], dtype=torch.float64)
        )

        midpoint = distributions.log_midpoint(first, second)

        assert bool(torch.isfinite(midpoint).all())
        assert midpoint.exp().sum().item() == pytest.approx(1.0, abs=1e-12)

    def test_log_sum_exp_of_a_uniform_row(self):
        """logsumexp of V zeros is ln V, computed independently."""

        for width in (1, 2, 10, 1000):

            value = distributions.log_sum_exp(
                torch.zeros(1, width, dtype=torch.float64)
            ).item()

            assert value == pytest.approx(math.log(width), abs=1e-12)


class TestFiniteness:

    def test_finite_logits_pass(self):
        distributions.assert_finite(torch.randn(16))

    @pytest.mark.parametrize(
        "bad", [float("nan"), float("inf"), float("-inf")]
    )
    def test_non_finite_logits_are_refused(self, bad):
        with pytest.raises(ValueError, match="refused rather than masked"):
            distributions.assert_finite(torch.tensor([1.0, bad]))

    def test_the_message_counts_both_kinds(self):
        with pytest.raises(ValueError) as error:
            distributions.assert_finite(
                torch.tensor([float("nan"), float("nan"), float("inf")])
            )

        assert "2 NaN" in str(error.value)
        assert "1 infinite" in str(error.value)

    def test_an_empty_tensor_is_vacuously_finite(self):
        distributions.assert_finite(torch.zeros(0))


class TestDeviceDiscipline:

    def test_same_device_passes(self):
        distributions.require_same_device(torch.zeros(2), torch.zeros(2))

    def test_cross_device_is_refused(self):
        if len(DEVICES) < 2:
            pytest.skip("needs two devices")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            distributions.require_same_device(
                torch.zeros(2, device=DEVICES[0]),
                torch.zeros(2, device=DEVICES[1]),
            )

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_casting_does_not_move_a_tensor(self, device):
        values = torch.randn(8, device=device, dtype=torch.float32)

        cast = distributions.to_metric_dtype(values, torch.float32)

        assert cast.device == values.device
        assert cast is values


class TestProbabilityValidation:

    def test_a_normalized_distribution_passes(self):
        distributions.validate_probabilities(
            torch.tensor([[0.25, 0.25, 0.5]])
        )

    def test_zero_entries_are_allowed(self):
        """A zero probability is a legitimate value; the log-space path
        never takes its logarithm in isolation."""

        distributions.validate_probabilities(
            torch.tensor([[0.0, 0.0, 1.0]])
        )

    def test_negative_entries_are_refused(self):
        with pytest.raises(ValueError, match="negative"):
            distributions.validate_probabilities(
                torch.tensor([[-0.1, 0.6, 0.5]])
            )

    def test_an_unnormalized_distribution_is_refused(self):
        with pytest.raises(ValueError, match="not normalized"):
            distributions.validate_probabilities(
                torch.tensor([[0.3, 0.3, 0.3]])
            )

    def test_log_probabilities_from_logits(self):
        logits = torch.tensor([[0.0, 1.0]])

        from_logits = distributions.log_probabilities_from(
            logits, are_logits=True
        )

        assert from_logits.exp().sum().item() == pytest.approx(1.0)

    def test_log_probabilities_from_probabilities(self):
        probabilities = torch.tensor([[0.25, 0.75]])

        values = distributions.log_probabilities_from(
            probabilities, are_logits=False
        )

        assert values[0, 0].item() == pytest.approx(math.log(0.25))
        assert values[0, 1].item() == pytest.approx(math.log(0.75))

    def test_a_zero_probability_gives_negative_infinity(self):
        """Mathematically correct, and the reason logits are preferred."""

        values = distributions.log_probabilities_from(
            torch.tensor([[0.0, 1.0]]), are_logits=False
        )

        assert values[0, 0].item() == -math.inf


class TestVocabularySize:

    @pytest.mark.parametrize(
        ("shape", "expected"),
        [((7,), 7), ((3, 7), 7), ((2, 3, 7), 7)],
    )
    def test_the_last_axis_is_the_vocabulary(self, shape, expected):
        assert (
            distributions.vocabulary_size(torch.zeros(*shape)) == expected
        )

    def test_a_scalar_has_no_vocabulary_axis(self):
        with pytest.raises(ValueError, match="no vocabulary axis"):
            distributions.vocabulary_size(torch.tensor(1.0))
