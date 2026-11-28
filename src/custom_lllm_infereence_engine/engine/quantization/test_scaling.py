"""Coverage for quantization.scaling.

Scales are computed per group over a 2-D (groups, group_size) tensor, stored in
a requested dtype, and the *stored* value is what reconstruction uses.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityManager,
)
from custom_lllm_infereence_engine.engine.quantization.scaling import (
    ScalingManager,
)

SCALE_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


def grouped_from(tensor, group_size=4, axis=0):
    return GranularityManager.prepare(
        tensor,
        QuantizationConfig(
            granularity=QuantizationGranularity.PER_GROUP,
            channel_axis=axis,
            group_size=group_size,
        ),
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

class TestValidation:

    @pytest.mark.parametrize(
        "tensor",
        [torch.randn(4), torch.randn(2, 3, 4), torch.tensor(1.0)],
        ids=["1d", "3d", "scalar"],
    )
    def test_only_two_dimensional_input_is_accepted(self, tensor):
        with pytest.raises(ValueError, match="two-dimensional"):
            ScalingManager.symmetric_scale(tensor, 127.0)

    def test_an_empty_grouped_tensor_is_refused(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            ScalingManager.symmetric_scale(torch.zeros(0, 4), 127.0)

    @pytest.mark.parametrize(
        "dtype", [torch.int8, torch.int32, torch.uint8, torch.bool]
    )
    def test_integer_input_is_refused(self, dtype):
        with pytest.raises(ValueError, match="floating-point"):
            ScalingManager.symmetric_scale(torch.ones(2, 4, dtype=dtype), 127.0)

    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), float("-inf")]
    )
    def test_nonfinite_input_is_refused(self, value):
        tensor = torch.ones(2, 4)
        tensor[1, 2] = value
        with pytest.raises(ValueError, match="NaN or infinity"):
            ScalingManager.symmetric_scale(tensor, 127.0)

    def test_a_finite_extreme_is_accepted(self):
        tensor = torch.full((2, 4), 3.0e38)
        scale = ScalingManager.symmetric_scale(tensor, 127.0)
        assert torch.isfinite(scale).all()


# ---------------------------------------------------------------------------
# Symmetric
# ---------------------------------------------------------------------------

class TestSymmetricScale:

    def test_scale_is_the_group_peak_over_qmax(self):
        grouped = torch.tensor([[1.0, -4.0], [2.0, 1.0]])
        scale = ScalingManager.symmetric_scale(grouped, 127.0)
        assert scale.shape == (2, 1)
        assert scale[0].item() == pytest.approx(4.0 / 127)
        assert scale[1].item() == pytest.approx(2.0 / 127)

    def test_each_group_is_scaled_independently(self):
        grouped = torch.tensor([[1.0, 1.0], [100.0, 100.0]])
        scale = ScalingManager.symmetric_scale(grouped, 7.0)
        assert scale[1].item() == pytest.approx(100.0 * scale[0].item())

    def test_the_peak_maps_onto_qmax(self):
        grouped = torch.tensor([[0.5, -3.0, 1.0, 2.0]])
        scale = ScalingManager.symmetric_scale(grouped, 7.0)
        assert (grouped / scale).abs().max().item() == pytest.approx(7.0)

    def test_an_all_zero_group_gets_a_unit_scale(self):
        grouped = torch.zeros(3, 4)
        scale = ScalingManager.symmetric_scale(grouped, 127.0)
        assert torch.all(scale == 1.0)

    def test_a_mix_of_zero_and_nonzero_groups(self):
        grouped = torch.tensor([[0.0, 0.0], [2.0, -1.0]])
        scale = ScalingManager.symmetric_scale(grouped, 7.0)
        assert scale[0].item() == 1.0
        assert scale[1].item() == pytest.approx(2.0 / 7)

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_a_constant_group(self, sign):
        grouped = torch.full((2, 4), sign * 3.0)
        scale = ScalingManager.symmetric_scale(grouped, 7.0)
        assert torch.allclose(scale, torch.full_like(scale, 3.0 / 7))

    @pytest.mark.parametrize("qmax", [0.0, -1.0, -127.0])
    def test_a_non_positive_qmax_is_refused(self, qmax):
        with pytest.raises(ValueError, match="qmax must be positive"):
            ScalingManager.symmetric_scale(torch.ones(2, 4), qmax)

    def test_padding_zeros_cannot_raise_the_peak(self):
        """abs().amax() ignores the zero pad, so a padded group scales on its
        real values alone."""
        padded, _ = grouped_from(torch.full((1, 6), 2.0), group_size=4)
        scale = ScalingManager.symmetric_scale(padded, 7.0)
        assert torch.allclose(scale, torch.full_like(scale, 2.0 / 7))

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_scale_stays_on_the_input_device(self, device):
        grouped = torch.randn(4, 8, device=device)
        scale = ScalingManager.symmetric_scale(grouped, 127.0)
        assert scale.device.type == device.type


# ---------------------------------------------------------------------------
# Asymmetric
# ---------------------------------------------------------------------------

class TestAsymmetricScale:

    def test_shapes_broadcast_against_the_groups(self):
        grouped, layout = grouped_from(torch.randn(3, 8), group_size=4)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert scale.shape == (layout.num_groups, 1)
        assert zero_point.shape == (layout.num_groups, 1)

    def test_the_zero_point_is_an_integer_tensor(self):
        grouped, layout = grouped_from(torch.randn(2, 8), group_size=4)
        _scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert zero_point.dtype is torch.int32

    def test_the_zero_point_stays_inside_the_code_range(self):
        grouped, layout = grouped_from(torch.randn(8, 16) * 50, group_size=8)
        _scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 15, layout
        )
        assert zero_point.min().item() >= 0
        assert zero_point.max().item() <= 15

    def test_zero_is_inside_the_represented_range(self):
        """The documented policy: the range is extended to include zero, so an
        all-positive group still represents 0 and keeps its zero point in
        range."""
        grouped, layout = grouped_from(torch.full((1, 4), 5.0), group_size=4)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert zero_point.item() == 0
        assert scale.item() == pytest.approx(5.0 / 255)

    def test_an_all_negative_group_puts_the_zero_point_at_the_top(self):
        grouped, layout = grouped_from(torch.full((1, 4), -5.0), group_size=4)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert zero_point.item() == 255
        assert scale.item() == pytest.approx(5.0 / 255)

    def test_an_all_zero_group_gets_a_unit_scale(self):
        grouped, layout = grouped_from(torch.zeros(2, 4), group_size=4)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert torch.all(scale == 1.0)
        assert torch.all(zero_point == 0)

    def test_a_round_trip_through_the_stored_scale(self):
        tensor = torch.randn(4, 16)
        grouped, layout = grouped_from(tensor, group_size=8)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        codes = torch.round(grouped / scale + zero_point).clamp(0, 255)
        restored = (codes - zero_point) * scale
        assert (grouped - restored).abs().max().item() < scale.max().item()

    def test_an_inverted_range_is_refused(self):
        grouped, layout = grouped_from(torch.randn(2, 4), group_size=4)
        with pytest.raises(ValueError, match="Invalid quantization range"):
            ScalingManager.asymmetric_scale(grouped, 255, 0, layout)

    def test_an_equal_range_is_refused(self):
        grouped, layout = grouped_from(torch.randn(2, 4), group_size=4)
        with pytest.raises(ValueError, match="Invalid quantization range"):
            ScalingManager.asymmetric_scale(grouped, 7, 7, layout)

    def test_a_layout_that_does_not_describe_the_payload_is_refused(self):
        grouped, _ = grouped_from(torch.randn(2, 8), group_size=4)
        _other, layout = grouped_from(torch.randn(3, 9), group_size=3)
        with pytest.raises(ValueError, match="does not match layout"):
            ScalingManager.asymmetric_scale(grouped, 0, 255, layout)

    def test_a_padded_layout_is_handled(self):
        """Padding slots are excluded from the per-group min and max."""
        tensor = torch.full((2, 10), 4.0)
        grouped, layout = grouped_from(tensor, group_size=4)
        assert layout.padding_per_channel == 2

        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert torch.allclose(scale, torch.full_like(scale, 4.0 / 255))
        assert torch.all(zero_point == 0)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_metadata_stays_on_the_input_device(self, device):
        grouped, layout = grouped_from(torch.randn(4, 32, device=device), group_size=8)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout
        )
        assert scale.device.type == device.type
        assert zero_point.device.type == device.type


# ---------------------------------------------------------------------------
# Scale storage dtype
# ---------------------------------------------------------------------------

class TestScaleStorage:

    @pytest.mark.parametrize("dtype", SCALE_DTYPES)
    def test_the_requested_dtype_is_honoured(self, dtype):
        scale = ScalingManager.symmetric_scale(torch.randn(4, 8), 127.0, dtype)
        assert scale.dtype is dtype

    @pytest.mark.parametrize("dtype", SCALE_DTYPES)
    def test_the_asymmetric_scale_dtype_is_honoured(self, dtype):
        grouped, layout = grouped_from(torch.randn(4, 8), group_size=4)
        scale, _zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout, dtype
        )
        assert scale.dtype is dtype

    @pytest.mark.parametrize("dtype", SCALE_DTYPES)
    def test_a_subnormal_scale_is_clamped_up_to_the_smallest_normal(self, dtype):
        """Underflow would otherwise store zero and make reconstruction
        collapse the whole group."""
        grouped = torch.full((1, 4), 1e-42)
        scale = ScalingManager.symmetric_scale(grouped, 1.0, dtype)
        assert scale.item() > 0
        assert scale.item() == pytest.approx(torch.finfo(dtype).tiny, rel=1e-3)

    def test_an_overflowing_scale_is_reported_not_silently_infinite(self):
        """float16 tops out near 65504, so a larger scale cannot be stored."""
        grouped = torch.full((1, 4), 3.0e38)
        with pytest.raises(ValueError, match="cannot be represented"):
            ScalingManager.symmetric_scale(grouped, 1.0, torch.float16)

    def test_float32_holds_what_float16_cannot(self):
        grouped = torch.full((1, 4), 3.0e38)
        scale = ScalingManager.symmetric_scale(grouped, 1.0, torch.float32)
        assert torch.isfinite(scale).all()

    def test_bfloat16_holds_the_wide_exponent(self):
        """bfloat16 keeps float32's exponent, so the same value fits."""
        grouped = torch.full((1, 4), 3.0e38)
        scale = ScalingManager.symmetric_scale(grouped, 1.0, torch.bfloat16)
        assert torch.isfinite(scale).all()

    def test_a_narrow_scale_dtype_loses_precision_but_stays_usable(self):
        grouped = torch.randn(8, 16)
        wide = ScalingManager.symmetric_scale(grouped, 127.0, torch.float32)
        narrow = ScalingManager.symmetric_scale(grouped, 127.0, torch.float16)
        assert torch.allclose(narrow.float(), wide, rtol=1e-2)

    def test_the_zero_point_is_derived_from_the_stored_scale(self):
        """Not from the unrounded one: encoding and decoding must agree."""
        grouped, layout = grouped_from(torch.randn(4, 8) * 3, group_size=4)
        scale, zero_point = ScalingManager.asymmetric_scale(
            grouped, 0, 255, layout, torch.float16
        )
        expected = torch.round(
            0 - grouped.amin(dim=1, keepdim=True).clamp_max(0)
            / scale.float()
        ).clamp(0, 255)
        assert torch.equal(zero_point.float(), expected)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

class TestNormalization:

    def test_normalize_divides_by_the_broadcast_scale(self):
        grouped = torch.tensor([[2.0, 4.0], [10.0, 20.0]])
        scale = torch.tensor([[2.0], [10.0]])
        assert torch.equal(
            ScalingManager.normalize(grouped, scale),
            torch.tensor([[1.0, 2.0], [1.0, 2.0]]),
        )

    def test_denormalize_is_the_inverse(self):
        grouped = torch.randn(4, 8)
        scale = ScalingManager.symmetric_scale(grouped, 127.0)
        normalized = ScalingManager.normalize(grouped, scale)
        assert torch.allclose(
            ScalingManager.denormalize(normalized, scale), grouped, atol=1e-5
        )

    def test_a_narrow_scale_is_promoted_for_the_arithmetic(self):
        grouped = torch.randn(4, 8)
        scale = ScalingManager.symmetric_scale(grouped, 127.0, torch.float16)
        normalized = ScalingManager.normalize(grouped, scale)
        assert normalized.dtype is torch.float32

    def test_normalizing_puts_the_peak_at_qmax(self):
        grouped = torch.randn(4, 8)
        scale = ScalingManager.symmetric_scale(grouped, 7.0)
        normalized = ScalingManager.normalize(grouped, scale)
        assert normalized.abs().max().item() == pytest.approx(7.0, rel=1e-4)
