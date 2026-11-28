"""100% statement + branch coverage for quantizers.common."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization.quantizers.common import (
    affine_quantize,
    pack_int4,
    pack_uint4,
    symmetric_quantize,
    unpack_int4,
    unpack_uint4,
)


class TestSymmetricQuantize:

    @pytest.mark.parametrize("bits, qmax", [(4, 7), (8, 127), (16, 32767)])
    def test_scale_is_the_peak_over_qmax(self, bits, qmax):
        weights = torch.tensor([-2.0, 1.0, 4.0])
        _values, scale = symmetric_quantize(weights, bits)
        assert scale.item() == pytest.approx(4.0 / qmax)

    @pytest.mark.parametrize("bits, qmax", [(4, 7), (8, 127), (16, 32767)])
    def test_values_stay_inside_the_signed_range(self, bits, qmax):
        weights = torch.randn(200) * 10
        values, _scale = symmetric_quantize(weights, bits)
        assert values.min().item() >= -qmax
        assert values.max().item() <= qmax

    def test_uses_the_absolute_peak_not_the_maximum(self):
        weights = torch.tensor([-8.0, 1.0])
        _values, scale = symmetric_quantize(weights, 8)
        assert scale.item() == pytest.approx(8.0 / 127)

    def test_the_peak_maps_to_qmax(self):
        weights = torch.tensor([-1.0, 0.5, 4.0])
        values, _scale = symmetric_quantize(weights, 8)
        assert values.max().item() == 127

    def test_round_trip_is_close(self):
        weights = torch.randn(500)
        values, scale = symmetric_quantize(weights, 8)
        assert torch.allclose(values * scale, weights, atol=0.05)

    def test_all_zero_input_uses_a_unit_scale(self):
        values, scale = symmetric_quantize(torch.zeros(10), 8)
        assert scale.item() == 1.0
        assert torch.all(values == 0)

    def test_a_unit_scale_keeps_the_round_trip_exact(self):
        zeros = torch.zeros(10)
        values, scale = symmetric_quantize(zeros, 8)
        assert torch.allclose(values * scale, zeros)

    def test_preserves_shape(self):
        values, _scale = symmetric_quantize(torch.randn(3, 5), 8)
        assert values.shape == (3, 5)

    def test_scale_lives_on_the_input_device(self):
        weights = torch.randn(4)
        _values, scale = symmetric_quantize(weights, 8)
        assert scale.device == weights.device

    def test_zero_input_scale_lives_on_the_input_device(self):
        weights = torch.zeros(4)
        _values, scale = symmetric_quantize(weights, 8)
        assert scale.device == weights.device

    def test_values_are_whole_numbers(self):
        values, _scale = symmetric_quantize(torch.randn(50), 8)
        assert torch.all(values == values.round())

    def test_returns_a_pair(self):
        assert len(symmetric_quantize(torch.randn(4), 8)) == 2


class TestAffineQuantize:

    @pytest.mark.parametrize("bits, qmax", [(4, 15), (8, 255)])
    def test_scale_spans_the_range(self, bits, qmax):
        weights = torch.tensor([-1.0, 3.0])
        _values, scale, _zero_point = affine_quantize(weights, bits)
        assert scale.item() == pytest.approx(4.0 / qmax)

    @pytest.mark.parametrize("bits, qmax", [(4, 15), (8, 255)])
    def test_values_stay_inside_the_unsigned_range(self, bits, qmax):
        weights = torch.randn(200) * 10
        values, _scale, _zero_point = affine_quantize(weights, bits)
        assert values.min().item() >= 0
        assert values.max().item() <= qmax

    def test_round_trip_is_close(self):
        weights = torch.randn(500)
        values, scale, zero_point = affine_quantize(weights, 8)
        assert torch.allclose((values - zero_point) * scale, weights, atol=0.05)

    def test_the_range_is_extended_down_to_zero(self):
        """An all-positive tensor is quantized over 0..max, not min..max."""
        _values, scale, zero_point = affine_quantize(torch.tensor([5.0, 6.0]), 8)
        assert scale.item() == pytest.approx(6.0 / 255)
        assert zero_point.item() == 0

    def test_the_range_is_extended_up_to_zero(self):
        """An all-negative tensor is quantized over min..0."""
        _values, scale, zero_point = affine_quantize(torch.tensor([-6.0, -5.0]), 8)
        assert scale.item() == pytest.approx(6.0 / 255)
        assert zero_point.item() == 255

    def test_a_straddling_range_is_left_alone(self):
        _values, scale, _zero_point = affine_quantize(torch.tensor([-2.0, 3.0]), 8)
        assert scale.item() == pytest.approx(5.0 / 255)

    @pytest.mark.parametrize(
        "weights",
        [
            torch.tensor([5.0, 6.0]),
            torch.tensor([-6.0, -5.0]),
            torch.tensor([-2.0, 3.0]),
            torch.full((8,), 7.0),
            torch.full((8,), -7.0),
        ],
        ids=["positive", "negative", "straddling", "constant", "constant-negative"],
    )
    def test_round_trips_within_half_a_step_whatever_the_range(self, weights):
        values, scale, zero_point = affine_quantize(weights, 8)
        reconstructed = (values - zero_point) * scale
        assert (weights - reconstructed).abs().max().item() <= scale.item() / 2 + 1e-6

    def test_zero_point_maps_the_minimum_to_zero(self):
        weights = torch.tensor([-2.0, 2.0])
        values, _scale, _zero_point = affine_quantize(weights, 8)
        assert values.min().item() == 0

    def test_all_positive_data_pins_the_zero_point_low(self):
        weights = torch.tensor([1.0, 5.0])
        _values, _scale, zero_point = affine_quantize(weights, 8)
        assert zero_point.item() == 0

    def test_all_negative_data_pushes_the_zero_point_up(self):
        weights = torch.tensor([-5.0, -1.0])
        _values, _scale, zero_point = affine_quantize(weights, 8)
        assert zero_point.item() > 0

    def test_a_nonzero_constant_spans_zero_to_that_value(self):
        """The extended range makes the span 0..5 rather than degenerate."""
        values, scale, zero_point = affine_quantize(torch.full((8,), 5.0), 8)
        assert scale.item() == pytest.approx(5.0 / 255)
        assert zero_point.item() == 0
        assert torch.all(values == 255)
        assert torch.allclose((values - zero_point) * scale, torch.full((8,), 5.0))

    def test_all_zero_input_uses_a_unit_scale(self):
        values, scale, zero_point = affine_quantize(torch.zeros(8), 8)
        assert scale.item() == 1.0
        assert torch.allclose((values - zero_point) * scale, torch.zeros(8))

    def test_unit_scale_lives_on_the_input_device(self):
        """Only an all-zero tensor still reaches the zero-scale guard."""
        weights = torch.zeros(4)
        _values, scale, _zero_point = affine_quantize(weights, 8)
        assert scale.item() == 1.0
        assert scale.device == weights.device

    def test_preserves_shape(self):
        values, _scale, _zero_point = affine_quantize(torch.randn(3, 5), 8)
        assert values.shape == (3, 5)

    def test_returns_a_triple(self):
        assert len(affine_quantize(torch.randn(4), 8)) == 3

    def test_values_are_whole_numbers(self):
        values, _scale, _zero_point = affine_quantize(torch.randn(50), 8)
        assert torch.all(values == values.round())


class TestPackInt4:

    def test_two_values_share_one_byte(self):
        packed = pack_int4(torch.tensor([1.0, 2.0]))
        assert packed.tolist() == [1 | (2 << 4)]
        assert packed.dtype is torch.uint8

    def test_negative_values_use_twos_complement(self):
        assert pack_int4(torch.tensor([-1.0])).tolist() == [15]

    def test_an_odd_count_is_padded(self):
        packed = pack_int4(torch.tensor([1.0, 2.0, 3.0]))
        assert packed.numel() == 2
        assert packed.tolist() == [1 | (2 << 4), 3]

    @pytest.mark.parametrize(
        "count, expected", [(1, 1), (2, 1), (3, 2), (4, 2), (7, 4), (8, 4)]
    )
    def test_byte_count_is_half_rounded_up(self, count, expected):
        assert pack_int4(torch.zeros(count)).numel() == expected

    def test_flattens_multi_dimensional_input(self):
        assert pack_int4(torch.zeros(3, 5)).numel() == 8

    def test_flattens_three_dimensional_input(self):
        assert pack_int4(torch.zeros(2, 3, 4)).numel() == 12

    def test_an_odd_multi_dimensional_count_is_padded(self):
        """Regression: torch.cat used to see a 2-D tensor and a 1-D pad."""
        assert pack_int4(torch.zeros(3, 5)).numel() == 8

    def test_out_of_range_values_wrap(self):
        """Documents the lack of a range check: 8 wraps to -8."""
        assert unpack_int4(pack_int4(torch.tensor([8.0])), 1).tolist() == [-8.0]


class TestUnpackInt4:

    def test_round_trips_the_whole_signed_range(self):
        values = torch.arange(-8, 8).float()
        assert unpack_int4(pack_int4(values), 16).tolist() == values.tolist()

    def test_count_truncates_the_padding(self):
        values = torch.tensor([1.0, 2.0, 3.0])
        assert unpack_int4(pack_int4(values), 3).tolist() == [1.0, 2.0, 3.0]

    def test_count_can_drop_real_values(self):
        values = torch.arange(-8, 8).float()
        assert unpack_int4(pack_int4(values), 4).tolist() == [-8.0, -7.0, -6.0, -5.0]

    def test_returns_floats(self):
        assert unpack_int4(pack_int4(torch.zeros(4)), 4).dtype is torch.float32

    def test_returns_a_flat_tensor(self):
        assert unpack_int4(pack_int4(torch.zeros(3, 5)), 15).shape == (15,)

    def test_values_at_the_sign_boundary(self):
        assert unpack_int4(pack_int4(torch.tensor([7.0, -8.0])), 2).tolist() == [
            7.0,
            -8.0,
        ]

    def test_zero_count_returns_nothing(self):
        assert unpack_int4(pack_int4(torch.zeros(4)), 0).numel() == 0


class TestPackUint4:

    def test_two_values_share_one_byte(self):
        packed = pack_uint4(torch.tensor([1.0, 2.0]))
        assert packed.tolist() == [1 | (2 << 4)]
        assert packed.dtype is torch.uint8

    def test_an_odd_count_is_padded(self):
        packed = pack_uint4(torch.tensor([1.0, 2.0, 3.0]))
        assert packed.numel() == 2
        assert packed.tolist() == [1 | (2 << 4), 3]

    @pytest.mark.parametrize(
        "count, expected", [(1, 1), (2, 1), (3, 2), (15, 8), (16, 8)]
    )
    def test_byte_count_is_half_rounded_up(self, count, expected):
        assert pack_uint4(torch.zeros(count)).numel() == expected

    def test_flattens_multi_dimensional_input(self):
        assert pack_uint4(torch.zeros(3, 5)).numel() == 8

    def test_an_odd_multi_dimensional_count_is_padded(self):
        """Regression: torch.cat used to see a 2-D tensor and a 1-D pad."""
        assert pack_uint4(torch.zeros(5, 3)).numel() == 8

    def test_the_top_of_the_range_packs(self):
        assert pack_uint4(torch.tensor([15.0, 15.0])).tolist() == [255]


class TestUnpackUint4:

    def test_round_trips_the_whole_unsigned_range(self):
        values = torch.arange(0, 16).float()
        assert unpack_uint4(pack_uint4(values), 16).tolist() == values.tolist()

    def test_never_sign_extends(self):
        """Unlike unpack_int4, values of 8 and above stay positive."""
        assert unpack_uint4(pack_uint4(torch.tensor([8.0])), 1).tolist() == [8.0]

    def test_count_truncates_the_padding(self):
        values = torch.tensor([1.0, 2.0, 3.0])
        assert unpack_uint4(pack_uint4(values), 3).tolist() == [1.0, 2.0, 3.0]

    def test_returns_floats(self):
        assert unpack_uint4(pack_uint4(torch.zeros(4)), 4).dtype is torch.float32

    def test_returns_a_flat_tensor(self):
        assert unpack_uint4(pack_uint4(torch.zeros(3, 5)), 15).shape == (15,)

    def test_zero_count_returns_nothing(self):
        assert unpack_uint4(pack_uint4(torch.zeros(4)), 0).numel() == 0
