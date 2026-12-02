"""JSON-safe number rendering, and the bounds that protect the machine."""

import json
import math
import struct

import pytest
import torch

from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import numbers


class TestJsonSafety:
    """JSON has no NaN or infinity, and quantization produces both."""

    def test_a_finite_float_carries_a_json_number(self):
        wrapped = numbers.number(0.5)

        assert wrapped.value == 0.5
        assert wrapped.special is None
        assert wrapped.is_finite is True

    @pytest.mark.parametrize(
        ("value", "special"),
        [
            (math.nan, "nan"),
            (math.inf, "+infinity"),
            (-math.inf, "-infinity"),
        ],
    )
    def test_a_non_finite_float_carries_null_and_a_tag(self, value, special):
        wrapped = numbers.number(value)

        assert wrapped.value is None
        assert wrapped.special == special
        assert wrapped.is_finite is False

    @pytest.mark.parametrize(
        "value", [math.nan, math.inf, -math.inf, 0.5, -0.0, 1e308]
    )
    def test_every_wrapped_value_is_valid_strict_json(self, value):
        """json.dumps(nan) emits a bare NaN token, which is not JSON. The
        wrapper is what prevents that reaching a browser."""

        encoded = json.dumps(
            numbers.number(value).as_dict(), allow_nan=False
        )

        assert json.loads(encoded)["text"]

    def test_negative_zero_is_tagged_rather_than_lost(self):
        """-0.0 == 0.0, so without a tag the sign would vanish — and the
        sign is the whole difference between E4M3 and E4M3FNUZ at 0x80."""

        assert numbers.number(-0.0).special == "-0"
        assert numbers.number(0.0).special is None
        assert numbers.number(-0.0).value == 0.0

    def test_optional_distinguishes_absent_from_nan(self):
        """None means 'does not apply here'; NaN means 'not a number'."""

        assert numbers.optional(None) is None
        assert numbers.optional(math.nan)["special"] == "nan"


class TestExactDecimals:

    def test_a_float_is_shown_as_the_value_it_really_is(self):
        """0.1 is not 0.1, and for a lesson about representation that is the
        entire subject."""

        assert numbers.exact_decimal(0.1) == (
            "0.1000000000000000055511151231257827021181583404541015625"
        )

    def test_a_dyadic_rational_terminates(self):
        assert numbers.exact_decimal(0.5) == "0.5"
        assert numbers.exact_decimal(1.9921875) == "1.9921875"

    def test_a_large_power_of_two_has_no_exponent_notation(self):
        assert numbers.exact_decimal(2.0**100) == str(2**100)

    def test_the_smallest_subnormal_needs_1074_places(self):
        """Long, and genuinely the number: 2**-1074 = 5**1074 / 10**1074."""

        expansion = numbers.exact_decimal(5e-324)

        assert expansion.startswith("0.")
        assert len(expansion.split(".")[1]) == 1074

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_a_non_finite_float_has_no_exact_expansion(self, value):
        with pytest.raises(ValueError, match="finite"):
            numbers.exact_decimal(value)

    def test_exact_fractions_read_better_than_decimals(self):
        assert numbers.exact_fraction(1.9921875) == "255/128"
        assert numbers.exact_fraction(2.0) == "2"


class TestBitPatterns:

    def test_fields_are_split_at_the_boundaries(self):
        pattern = numbers.bit_pattern(0b0_11111110_1111111, 16, 8, 7)

        assert pattern.sign_bits == "0"
        assert pattern.exponent_bits == "11111110"
        assert pattern.mantissa_bits == "1111111"
        assert pattern.grouped == "0 11111110 1111111"

    def test_the_hexadecimal_is_padded_to_the_width(self):
        assert numbers.bit_pattern(1, 8, 4, 3).hexadecimal == "0x01"
        assert numbers.bit_pattern(1, 16, 5, 10).hexadecimal == "0x0001"

    def test_a_code_too_wide_for_the_format_is_refused(self):
        with pytest.raises(ValueError, match="does not fit"):
            numbers.bit_pattern(256, 8, 4, 3)

    def test_fields_that_do_not_sum_to_the_width_are_refused(self):
        with pytest.raises(ValueError, match="is not"):
            numbers.bit_pattern(0, 8, 4, 4)

    @pytest.mark.parametrize(
        ("value", "dtype", "expected"),
        [
            (1.0, torch.float32, 0x3F800000),
            (-2.0, torch.float32, 0xC0000000),
            (1.0, torch.float64, 0x3FF0000000000000),
        ],
    )
    def test_code_of_matches_struct(self, value, dtype, expected):
        """Checked against struct, which is an independent encoder."""

        assert numbers.code_of(value, dtype) == expected

    def test_code_of_a_narrow_dtype_goes_through_torch(self):
        assert numbers.code_of(1.0, torch.float16) == 0x3C00
        assert numbers.code_of(2.0, torch.float8_e4m3fn) == 0x40

    def test_an_unsupported_dtype_is_refused(self):
        with pytest.raises(ValueError, match="No bit-level encoding"):
            numbers.code_of(1.0, torch.int32)


class TestScalarHandling:

    def test_a_zero_dimensional_tensor_is_accepted(self):
        assert numbers.number(torch.tensor(2.5)).value == 2.5

    def test_a_multi_element_tensor_is_refused(self):
        with pytest.raises(ValueError, match="takes a scalar"):
            numbers.number(torch.tensor([1.0, 2.0]))

    def test_none_is_refused(self):
        with pytest.raises(ValueError, match="not None"):
            numbers.number(None)

    def test_a_sequence_can_be_truncated_visibly(self):
        wrapped = numbers.sequence([1.0, 2.0, 3.0, 4.0], limit=2)

        assert len(wrapped) == 2

    def test_tensor_values_are_row_major(self):
        values = numbers.tensor_values(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

        assert [item["value"] for item in values] == [1.0, 2.0, 3.0, 4.0]


class TestAllocationLimits:

    def test_a_reasonable_shape_reports_its_cost(self):
        budget = limits.validate_shape((64, 128))

        assert budget.elements == 8192
        assert budget.bytes_at_float32 == 32768
        assert "8,192 elements" in budget.summary

    def test_too_many_elements_is_refused(self):
        with pytest.raises(limits.LimitExceeded) as raised:
            limits.validate_shape((8192, 8192))

        assert raised.value.what == "element count"

    def test_too_many_dimensions_is_refused(self):
        with pytest.raises(limits.LimitExceeded, match="dimensions"):
            limits.validate_shape((2, 2, 2, 2, 2))

    def test_one_pathological_dimension_is_refused(self):
        with pytest.raises(limits.LimitExceeded, match="dimension size"):
            limits.validate_shape((100_000, 1))

    @pytest.mark.parametrize("shape", [(), (0,), (-1,), (2.5,), (True,)])
    def test_a_shape_that_is_not_a_shape_is_refused(self, shape):
        with pytest.raises(ValueError):
            limits.validate_shape(shape)

    def test_the_refusal_names_the_bound_so_it_is_not_a_surprise(self):
        with pytest.raises(limits.LimitExceeded) as raised:
            limits.validate_detail_request(limits.MAX_DETAIL_ELEMENTS + 1)

        assert str(raised.value.limit) in str(raised.value)
        assert "GET /api/v1/learning/limits" in str(raised.value)

    def test_iteration_counts_are_bounded(self):
        limits.validate_iterations(10, 3)

        with pytest.raises(limits.LimitExceeded):
            limits.validate_iterations(limits.MAX_BENCHMARK_ITERATIONS + 1)

        with pytest.raises(limits.LimitExceeded):
            limits.validate_iterations(
                1, limits.MAX_BENCHMARK_WARMUP_ITERATIONS + 1
            )

    @pytest.mark.parametrize("iterations", [0, -1])
    def test_a_non_positive_iteration_count_is_refused(self, iterations):
        with pytest.raises(ValueError):
            limits.validate_iterations(iterations)

    def test_a_negative_warmup_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            limits.validate_iterations(1, -1)

    @pytest.mark.parametrize("group_size", [0, -8, 10**9, 2.5, True])
    def test_an_invalid_group_size_is_refused(self, group_size):
        with pytest.raises((ValueError, limits.LimitExceeded)):
            limits.validate_group_size(group_size)

    def test_the_published_limits_are_json_safe(self):
        published = limits.as_dict()

        json.dumps(published, allow_nan=False)

        assert published["max_tensor_elements"] == limits.MAX_TENSOR_ELEMENTS
        assert "allocate" in published["note"]
