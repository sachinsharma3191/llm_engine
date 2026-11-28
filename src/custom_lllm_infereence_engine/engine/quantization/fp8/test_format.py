"""The FP8 format specifications, checked against their own bit layouts.

These tests do not consult the software codec or the native backend: they
check that ``Fp8Format`` describes E4M3, E5M2 and the two FNUZ variants
correctly, independently derived. The codec tests then check that both
backends implement what is described here, and the native comparison closes
the loop: if the spec were wrong in the same way the codec is, the native
comparison would still catch it.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType

from .format import (
    E4M3,
    E4M3FNUZ,
    E5M2,
    E5M2FNUZ,
    FP8_FORMATS,
    NAN,
    NEGATIVE_INFINITY,
    POSITIVE_INFINITY,
    Fp8Format,
    OverflowBehaviour,
    format_for,
    is_fp8,
)

FORMATS = [E4M3, E5M2, E4M3FNUZ, E5M2FNUZ]

FORMAT_IDS = [fmt.precision.value for fmt in FORMATS]


def native_table(fmt: Fp8Format) -> torch.Tensor:
    """All 256 codes decoded by this PyTorch build's own conversion."""

    dtype = getattr(torch, fmt.dtype_name)

    return torch.arange(256, dtype=torch.uint8).view(dtype).float()


# ---------------------------------------------------------------------------
# The four specifications
# ---------------------------------------------------------------------------

class TestDeclaredLayouts:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_bits_add_up_to_eight(self, fmt):
        assert fmt.exponent_bits + fmt.mantissa_bits + 1 == 8

    def test_e4m3_layout(self):
        assert (E4M3.exponent_bits, E4M3.mantissa_bits) == (4, 3)
        assert E4M3.exponent_bias == 7
        assert E4M3.has_signed_zero is True
        assert E4M3.has_infinity is False
        assert E4M3.overflow is OverflowBehaviour.SATURATE

    def test_e5m2_layout(self):
        assert (E5M2.exponent_bits, E5M2.mantissa_bits) == (5, 2)
        assert E5M2.exponent_bias == 15
        assert E5M2.has_infinity is True
        assert E5M2.overflow is OverflowBehaviour.INFINITY

    @pytest.mark.parametrize("fmt", [E4M3FNUZ, E5M2FNUZ], ids=["e4m3", "e5m2"])
    def test_the_fnuz_variants_differ_in_three_ways(self, fmt):
        """One NaN at 0x80, no signed zero, and a bias one larger."""
        plain = E4M3 if fmt is E4M3FNUZ else E5M2

        assert fmt.has_signed_zero is False
        assert fmt.has_infinity is False
        assert fmt.nan_code == 0x80
        assert fmt.exponent_bias == plain.exponent_bias + 1

    def test_the_fnuz_bias_halves_the_range(self):
        assert E4M3FNUZ.max_finite == 240.0
        assert E4M3.max_finite == 448.0
        # Not exactly half, because E4M3 also spends the would-be infinity
        # exponent on finite values.
        assert E4M3FNUZ.max_finite < E4M3.max_finite

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_precision_maps_back_to_the_format(self, fmt):
        assert format_for(fmt.precision) is fmt

    def test_a_non_fp8_precision_is_refused(self):
        with pytest.raises(ValueError, match="is not an FP8 format"):
            format_for(PrecisionType.INT8)

    def test_is_fp8_recognises_the_four(self):
        for precision in PrecisionType:
            assert is_fp8(precision) is (precision in FP8_FORMATS)

    def test_is_fp8_tolerates_a_non_precision(self):
        assert is_fp8("not a precision") is False

    def test_the_registry_holds_exactly_four(self):
        assert len(FP8_FORMATS) == 4
        assert set(FP8_FORMATS) == {fmt.precision for fmt in FORMATS}


class TestRejectedSpecifications:
    """The dataclass refuses a layout that cannot exist."""

    def test_bits_that_do_not_leave_room_for_the_sign(self):
        with pytest.raises(ValueError, match="no room for the sign bit"):
            Fp8Format(
                precision=PrecisionType.FP8_E4M3,
                dtype_name="float8_e4m3fn",
                exponent_bits=4,
                mantissa_bits=4,
                exponent_bias=7,
                has_signed_zero=True,
                has_infinity=False,
                overflow=OverflowBehaviour.SATURATE,
            )

    def test_infinities_that_overflow_somewhere_else(self):
        with pytest.raises(ValueError, match="has infinities but does not"):
            Fp8Format(
                precision=PrecisionType.FP8_E5M2,
                dtype_name="float8_e5m2",
                exponent_bits=5,
                mantissa_bits=2,
                exponent_bias=15,
                has_signed_zero=True,
                has_infinity=True,
                overflow=OverflowBehaviour.SATURATE,
            )

    def test_an_fnuz_format_with_infinities(self):
        with pytest.raises(ValueError, match="spends the infinity encodings"):
            Fp8Format(
                precision=PrecisionType.FP8_E4M3FNUZ,
                dtype_name="float8_e4m3fnuz",
                exponent_bits=4,
                mantissa_bits=3,
                exponent_bias=8,
                has_signed_zero=False,
                has_infinity=True,
                overflow=OverflowBehaviour.INFINITY,
            )


# ---------------------------------------------------------------------------
# All 256 codes, against the native conversion
# ---------------------------------------------------------------------------

class TestDecodeAgainstNative:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_every_one_of_the_256_codes(self, fmt):
        """The specification's meaning for each code is torch's meaning.

        1024 assertions across the four formats, not a sample: a
        transcription error in one exponent would otherwise hide behind the
        hundreds of codes that happen to agree.
        """
        native = native_table(fmt)

        for code in range(256):

            expected = native[code].item()
            actual = fmt.decode(code)

            if isinstance(actual, str):
                if actual == NAN:
                    assert math.isnan(expected), code
                elif actual == POSITIVE_INFINITY:
                    assert expected == math.inf, code
                else:
                    assert expected == -math.inf, code

            else:
                assert actual == expected, code

    @pytest.mark.parametrize("fmt", [E4M3, E5M2], ids=["e4m3", "e5m2"])
    def test_signed_zero_is_distinguishable_from_zero(self, fmt):
        """A float compares -0.0 == 0.0, so the sign is checked by copysign.

        Parametrized over the two formats that have a negative zero; the
        FNUZ pair is covered by the test below, which asserts they have
        exactly one zero.
        """
        assert fmt.decode(0x00) == 0.0
        assert fmt.decode(0x80) == 0.0
        assert math.copysign(1.0, fmt.decode(0x00)) == 1.0
        assert math.copysign(1.0, fmt.decode(0x80)) == -1.0

    @pytest.mark.parametrize("fmt", [E4M3FNUZ, E5M2FNUZ], ids=["e4m3", "e5m2"])
    def test_an_fnuz_format_has_one_zero_and_one_nan(self, fmt):
        table = fmt.decode_table()

        assert sum(1 for value in table if value == 0.0) == 1
        assert sum(1 for value in table if value == NAN) == 1
        assert table[0x80] == NAN

    def test_e4m3_spends_the_infinity_codes_on_values(self):
        table = E4M3.decode_table()

        assert POSITIVE_INFINITY not in table
        assert sum(1 for value in table if value == NAN) == 2
        assert E4M3.finite_code_count == 254

    def test_e5m2_keeps_its_infinities(self):
        table = E5M2.decode_table()

        assert table[0x7C] == POSITIVE_INFINITY
        assert table[0xFC] == NEGATIVE_INFINITY
        assert sum(1 for value in table if value == NAN) == 6
        assert E5M2.finite_code_count == 248

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_code_outside_a_byte_is_refused(self, fmt):
        for code in (-1, 256, 1000):
            with pytest.raises(ValueError, match="is not an 8-bit code"):
                fmt.decode(code)


# ---------------------------------------------------------------------------
# Derived values
# ---------------------------------------------------------------------------

class TestDerivedValues:

    @pytest.mark.parametrize(
        ("fmt", "expected"),
        [(E4M3, 448.0), (E5M2, 57344.0), (E4M3FNUZ, 240.0), (E5M2FNUZ, 57344.0)],
        ids=FORMAT_IDS,
    )
    def test_max_finite(self, fmt, expected):
        assert fmt.max_finite == expected

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_max_finite_is_the_largest_value_torch_holds(self, fmt):
        native = native_table(fmt)

        assert fmt.max_finite == native[torch.isfinite(native)].max().item()

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_subnormal_and_normal_boundaries(self, fmt):
        """The smallest normal is one mantissa step above the subnormals.

        A subnormal has no implicit leading one, so the largest subnormal is
        the smallest normal minus one subnormal step.
        """
        step = fmt.smallest_subnormal
        largest_subnormal = fmt.magnitude_of(0, fmt.max_mantissa_field)

        assert fmt.smallest_normal == pytest.approx(
            largest_subnormal + step
        )
        assert step == fmt.smallest_normal / fmt.mantissa_divisor

    @pytest.mark.parametrize(
        ("fmt", "subnormal", "normal"),
        [
            (E4M3, 2.0**-9, 2.0**-6),
            (E5M2, 2.0**-16, 2.0**-14),
            (E4M3FNUZ, 2.0**-10, 2.0**-7),
            (E5M2FNUZ, 2.0**-17, 2.0**-15),
        ],
        ids=FORMAT_IDS,
    )
    def test_the_subnormal_thresholds_are_per_format(
        self, fmt, subnormal, normal
    ):
        """Each format's own thresholds, not one shared figure.

        The FNUZ bias shifts both down by a factor of two, and the two
        exponent widths differ by four orders of magnitude.
        """
        assert fmt.smallest_subnormal == subnormal
        assert fmt.smallest_normal == normal

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_overflow_threshold_is_the_midpoint(self, fmt):
        assert fmt.overflow_threshold == (
            fmt.max_finite + fmt.first_unrepresentable
        ) / 2

    @pytest.mark.parametrize(
        ("fmt", "threshold"),
        [(E4M3, 480.0), (E5M2, 61440.0), (E4M3FNUZ, 248.0), (E5M2FNUZ, 61440.0)],
        ids=FORMAT_IDS,
    )
    def test_the_overflow_thresholds(self, fmt, threshold):
        assert fmt.overflow_threshold == threshold

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_max_finite_code_decodes_to_max_finite(self, fmt):
        assert fmt.decode(fmt.max_finite_code) == fmt.max_finite
        assert isinstance(fmt.decode(fmt.max_finite_code + 1), str)


class TestMagnitudeTable:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_it_ascends(self, fmt):
        table = fmt.magnitude_table()

        assert table == sorted(table)
        assert len(set(table)) == len(table)

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_index_is_the_code(self, fmt):
        """What makes the software encoder a single search.

        If this ever stopped holding, round-to-nearest-even would silently
        become round-to-nearest-something-else, so it is asserted rather
        than commented.
        """
        table = fmt.magnitude_table()

        for code in range(fmt.max_finite_code + 1):
            assert table[code] == fmt.decode(code)

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_it_starts_at_zero(self, fmt):
        assert fmt.magnitude_table()[0] == 0.0

    @pytest.mark.parametrize("fmt", [E5M2, E4M3FNUZ, E5M2FNUZ], ids=["e5m2", "e4m3fnuz", "e5m2fnuz"])
    def test_a_non_saturating_format_gets_a_sentinel(self, fmt):
        table = fmt.magnitude_table()

        assert len(table) == fmt.max_finite_code + 2
        assert table[-1] == fmt.first_unrepresentable
        assert fmt.overflow_code == fmt.max_finite_code + 1

    def test_a_saturating_format_gets_none(self):
        table = E4M3.magnitude_table()

        assert len(table) == E4M3.max_finite_code + 1
        assert table[-1] == E4M3.max_finite

        with pytest.raises(ValueError, match="saturates and has no overflow"):
            E4M3.overflow_code

    def test_the_sentinel_code_is_what_overflow_produces(self):
        assert E5M2.overflow_code == 0x7C  # +inf
        assert E4M3FNUZ.overflow_code == 0x80  # NaN
        assert E5M2FNUZ.overflow_code == 0x80


class TestReporting:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_as_dict_is_json_shaped(self, fmt):
        described = fmt.as_dict()

        assert described["precision"] == fmt.precision.value
        assert described["dtype_name"] == fmt.dtype_name
        assert described["overflow"] == fmt.overflow.value
        assert described["max_finite"] == fmt.max_finite
        assert described["finite_codes"] == fmt.finite_code_count

        for value in described.values():
            assert isinstance(value, (str, int, float, bool))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_nan_signedness_follows_the_shape(self, fmt):
        assert fmt.nan_is_signed is fmt.has_signed_zero
