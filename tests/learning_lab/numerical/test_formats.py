"""The format registry against the sources it claims to come from.

The Learning Lab's central claim is that it reuses the engine rather than
reimplementing it. These tests are that claim, checked.

Deliberately *not* duplicated here: the engine's own
``engine/quantization/fp8/test_format.py`` already asserts that
``Fp8Format`` decodes all 256 codes the way torch does, for each of the four
FP8 formats. Repeating it would test the same code twice. What is new, and
therefore tested here, is that the adapter layer's generic field arithmetic
reproduces the engine's answer — a different implementation reaching the same
numbers.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp4 import (
    FP4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
    NF4Quantizer,
)
from custom_lllm_infereence_engine.learning_lab.adapters import formats

FLOAT_SPECS = formats.float_formats()

FLOAT_IDS = [spec.precision.value for spec in FLOAT_SPECS]

NARROW_SPECS = [spec for spec in FLOAT_SPECS if spec.total_bits <= 8]

NARROW_IDS = [spec.precision.value for spec in NARROW_SPECS]

WIDE_SPECS = [spec for spec in FLOAT_SPECS if spec.total_bits > 8]

WIDE_IDS = [spec.precision.value for spec in WIDE_SPECS]


class TestDerivedLayoutsMatchTheirSources:

    @pytest.mark.parametrize("spec", WIDE_SPECS, ids=WIDE_IDS)
    def test_a_wide_layout_is_torchs_own(self, spec):
        """The layout is read out of torch.finfo, not typed in.

        eps is exactly 2**-mantissa_bits, so the mantissa width is derivable;
        the exponent width is the remainder; the bias follows. If any of the
        three were wrong, the maximum and the smallest normal would not come
        back equal to torch's.
        """
        info = torch.finfo(spec.dtype)

        assert spec.total_bits == info.bits
        assert 2.0**-spec.mantissa_bits == info.eps
        assert spec.max_finite == info.max
        assert spec.smallest_normal == info.tiny

    @pytest.mark.parametrize("spec", NARROW_SPECS, ids=NARROW_IDS)
    def test_a_narrow_layouts_fields_sum_to_its_width(self, spec):
        assert (
            spec.sign_bits + spec.exponent_bits + spec.mantissa_bits
            == spec.total_bits
        )

    @pytest.mark.parametrize("spec", FLOAT_SPECS, ids=FLOAT_IDS)
    def test_every_code_decodes_as_the_engine_or_torch_says(self, spec):
        """The adapter's generic decoder against the authoritative one.

        For FP8 the authority is the engine's own specification; for FP4 it is
        the engine's table; for the wide formats it is torch, reached by
        re-encoding the decoded value and checking the bits come back.
        """
        if spec.engine_format is not None:

            for code in range(spec.total_codes):
                assert spec.decode(code) == spec.engine_format.decode(code)

            return

        if spec.engine_table is not None:

            for code in range(spec.total_codes):
                assert spec.decode(code) == spec.engine_table[code]

            return

        # Wide format: sample, because 2**64 codes cannot be enumerated.
        for code in (0, 1, 2, spec.total_codes - 1, spec.total_codes // 2):

            decoded = spec.decode(code)

            if isinstance(decoded, str):
                continue

            from custom_lllm_infereence_engine.learning_lab.adapters import (
                numbers,
            )

            assert numbers.code_of(decoded, spec.dtype) == code

    def test_fp4_reproduces_the_engines_sixteen_entries(self):
        """All 16 E2M1 codes, against FP4Quantizer.DECODE."""

        spec = formats.float_format(PrecisionType.FP4_E2M1)

        assert spec.total_codes == 16

        for code in range(16):
            assert spec.decode(code) == FP4Quantizer.DECODE[code]

        magnitudes = sorted({abs(value) for value in FP4Quantizer.DECODE})

        assert magnitudes == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    def test_nf4_carries_the_engines_sixteen_entries(self):
        """All 16 NF4 codebook entries, against NF4Quantizer.CODEBOOK."""

        spec = formats.codebook_format(PrecisionType.NF4)

        assert spec.total_codes == 16
        assert len(spec.values) == 16

        for code in range(16):
            assert spec.decode(code) == NF4Quantizer.CODEBOOK[code]

    def test_nf4_is_asymmetric_which_is_the_point_of_it(self):
        """A lesson that called NF4 symmetric would be teaching something
        false: its table is normal quantiles, not a linear grid."""

        spec = formats.codebook_format(PrecisionType.NF4)

        assert spec.is_symmetric is False
        assert spec.max_finite == 1.0
        assert spec.min_value == -1.0

    def test_the_self_check_agrees_everywhere(self):
        assert formats.all_checks_pass() is True


class TestHandComputedValues:
    """Values worked out independently of the implementation.

    Each expected number below is derivable by hand from the format's
    definition, so these tests would fail if the adapter and the engine were
    wrong in the same way — which the agreement tests above cannot detect.
    """

    @pytest.mark.parametrize(
        ("precision", "expected"),
        [
            # (2 - 2**-52) * 2**1023
            ("fp64", 1.7976931348623157e308),
            # (2 - 2**-23) * 2**127
            ("fp32", 3.4028234663852886e38),
            # (2 - 2**-10) * 2**15 = 2047/1024 * 32768
            ("fp16", 65504.0),
            # 255/128 * 2**127
            ("bf16", 3.3895313892515355e38),
            # 15/8 * 2**8, the all-ones exponent kept for values
            ("fp8_e4m3", 448.0),
            # 7/4 * 2**15, the all-ones exponent spent on infinity
            ("fp8_e5m2", 57344.0),
            # 15/8 * 2**7: bias 8 rather than 7 halves the reach
            ("fp8_e4m3fnuz", 240.0),
            ("fp8_e5m2fnuz", 57344.0),
            # 3/2 * 2**2
            ("fp4_e2m1", 6.0),
        ],
    )
    def test_largest_finite_value(self, precision, expected):
        assert formats.float_format(precision).max_finite == expected

    @pytest.mark.parametrize(
        ("precision", "subnormal", "normal"),
        [
            ("fp16", 2.0**-24, 2.0**-14),
            ("bf16", 2.0**-133, 2.0**-126),
            ("fp8_e4m3", 2.0**-9, 2.0**-6),
            ("fp8_e5m2", 2.0**-16, 2.0**-14),
            ("fp8_e4m3fnuz", 2.0**-10, 2.0**-7),
            ("fp8_e5m2fnuz", 2.0**-17, 2.0**-15),
        ],
    )
    def test_smallest_values(self, precision, subnormal, normal):
        spec = formats.float_format(precision)

        assert spec.smallest_subnormal == subnormal
        assert spec.smallest_normal == normal

    @pytest.mark.parametrize(
        ("precision", "bias"),
        [
            ("fp64", 1023),
            ("fp32", 127),
            ("fp16", 15),
            ("bf16", 127),
            ("fp8_e4m3", 7),
            ("fp8_e5m2", 15),
            ("fp8_e4m3fnuz", 8),
            ("fp8_e5m2fnuz", 16),
            ("fp4_e2m1", 1),
        ],
    )
    def test_exponent_bias(self, precision, bias):
        assert formats.float_format(precision).exponent_bias == bias

    def test_bf16_max_significand_is_exactly_255_over_128(self):
        """1.9921875 exactly, as an integer ratio rather than a float."""

        spec = formats.float_format("bf16")

        assert spec.max_significand.numerator == 255
        assert spec.max_significand.denominator == 128
        assert float(spec.max_significand) == 1.9921875

    def test_e4m3_keeps_the_binade_ieee_spends(self):
        """Why 448 and not 240: E4M3 does not reserve its top exponent.

        An IEEE-rule format with four exponent bits and bias 7 would stop at
        15/8 * 2**7 = 240. E4M3 reaches 15/8 * 2**8 = 448 because only the
        single all-ones-mantissa code is NaN.
        """
        spec = formats.float_format("fp8_e4m3")

        assert spec.reserves_top_exponent is False
        assert spec.max_finite_exponent_field == spec.max_exponent_field
        assert spec.max_finite == 448.0

        ieee_rule_maximum = float(spec.max_significand) * 2.0 ** (
            spec.max_exponent_field - 1 - spec.exponent_bias
        )

        assert ieee_rule_maximum == 240.0

    def test_e5m2_does_reserve_its_top_exponent(self):
        spec = formats.float_format("fp8_e5m2")

        assert spec.reserves_top_exponent is True
        assert spec.max_finite_exponent_field == spec.max_exponent_field - 1

    def test_the_fnuz_pair_trades_signed_zero_for_a_nan(self):
        for precision in ("fp8_e4m3fnuz", "fp8_e5m2fnuz"):

            spec = formats.float_format(precision)

            assert spec.has_signed_zero is False
            assert spec.has_infinity is False

            table = [spec.decode(code) for code in range(256)]

            assert sum(1 for value in table if value == 0.0) == 1
            assert sum(1 for value in table if value == formats.NAN) == 1
            assert table[0x80] == formats.NAN

    @pytest.mark.parametrize(
        ("precision", "threshold"),
        [
            ("fp8_e4m3", 480.0),
            ("fp8_e5m2", 61440.0),
            ("fp8_e4m3fnuz", 248.0),
            ("fp8_e5m2fnuz", 61440.0),
        ],
    )
    def test_overflow_thresholds_are_the_midpoints(self, precision, threshold):
        """The midpoint between the maximum and the value that would be next.

        248 for E4M3FNUZ: (240 + 256) / 2, where 256 = 2**(15+1-8).
        """
        from custom_lllm_infereence_engine.learning_lab.adapters import (
            derivations,
        )

        spec = formats.float_format(precision)

        assert derivations._overflow_threshold(spec) == threshold

    def test_fp64s_overflow_threshold_is_unreachable(self):
        """Above float64's own range, so only infinity overflows it."""

        from custom_lllm_infereence_engine.learning_lab.adapters import (
            derivations,
        )

        spec = formats.float_format("fp64")

        assert math.isinf(derivations._overflow_threshold(spec))


class TestRegistryBoundaries:

    def test_a_codebook_format_is_refused_as_a_float_layout(self):
        """NF4 has no exponent, so asking for its fields is an error rather
        than a zero."""

        with pytest.raises(ValueError, match="codebook format"):
            formats.float_format("nf4")

    @pytest.mark.parametrize(
        "precision", ["int8", "uint8", "int4", "uint4", "int16", "int32"]
    )
    def test_an_integer_format_is_not_a_float_layout(self, precision):

        with pytest.raises(ValueError, match="not a floating-point format"):
            formats.float_format(precision)

        assert formats.is_float_format(precision) is False

    def test_an_unknown_precision_is_refused(self):
        with pytest.raises(ValueError):
            formats.float_format("fp128")

    def test_any_format_accepts_both_kinds(self):
        assert formats.any_format("nf4").precision is PrecisionType.NF4
        assert formats.any_format("fp32").precision is PrecisionType.FP32

    def test_the_presentation_order_covers_every_covered_format(self):
        assert len(formats.FLOAT_FORMAT_ORDER) == 9
        assert len(formats.ALL_FORMAT_ORDER) == 10
        assert set(formats.ALL_FORMAT_ORDER) < set(PrecisionType)

    def test_a_spec_describes_itself_as_json_safe_data(self):
        for spec in FLOAT_SPECS:

            described = spec.as_dict()

            for key, value in described.items():
                assert isinstance(
                    value, (str, int, float, bool, list, type(None))
                ), key
