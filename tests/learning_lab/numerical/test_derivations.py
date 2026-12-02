"""The step-by-step derivations, against the real conversions.

A derivation is a teaching artefact, so the risk is not that it crashes but
that it is *plausibly wrong* — a confident walk-through ending in a number
the engine would never produce. Every test here therefore compares the
derivation's conclusion against the authoritative conversion rather than
against a transcription of it.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization.fp8 import Fp8Codec
from custom_lllm_infereence_engine.learning_lab.adapters import (
    derivations,
    formats,
)

SPECS = formats.float_formats()

IDS = [spec.precision.value for spec in SPECS]

NARROW = [spec for spec in SPECS if spec.total_bits <= 8]

NARROW_IDS = [spec.precision.value for spec in NARROW]

TOPICS = sorted(derivations.TOPICS)


def midpoints(spec):
    """Every tie the format has, where ties are decidable by hand."""

    magnitudes = sorted(
        {
            abs(value)
            for value in (
                spec.decode(code) for code in range(spec.total_codes)
            )
            if isinstance(value, float)
        }
    )

    return [(low + high) / 2 for low, high in zip(magnitudes, magnitudes[1:])]


class TestEveryDerivationIsVerified:

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    @pytest.mark.parametrize("topic", TOPICS)
    def test_the_conclusion_agrees_with_its_source(self, spec, topic):
        walked = derivations.derive(spec, topic)

        assert walked.verification["agrees"] is True
        assert walked.step_count >= 4
        assert walked.conclusion

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    def test_max_finite_takes_twelve_steps(self, spec):
        """The integration brief specifies a twelve-step walk, and the same
        twelve apply to every format — only step five's content changes."""

        walked = derivations.derive(spec, "max_finite")

        assert walked.step_count == 12

        titles = [step.title for step in walked.steps]

        assert titles[0] == "Name the fields"
        assert titles[-1] == "The complete bit pattern"

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    def test_steps_are_numbered_from_one_without_gaps(self, spec):
        for topic in TOPICS:

            walked = derivations.derive(spec, topic)

            assert [step.index for step in walked.steps] == list(
                range(1, walked.step_count + 1)
            )

    def test_an_unknown_topic_is_refused(self):
        with pytest.raises(ValueError, match="Unknown derivation topic"):
            derivations.derive(formats.float_format("fp32"), "nonsense")


class TestTheBriefsWorkedExample:
    """BF16's maximum, which the integration brief walks through by hand."""

    @pytest.fixture
    def walked(self):
        return derivations.derive(formats.float_format("bf16"), "max_finite")

    def test_the_fields_and_bias(self, walked):
        detail = walked.steps[0].detail

        assert detail["exponent_bits"] == 8
        assert detail["mantissa_bits"] == 7
        assert detail["exponent_bias"] == 127

    def test_eight_exponent_bits_give_256_combinations(self, walked):
        assert walked.steps[1].detail["combinations"] == 256

    def test_counting_starts_at_zero(self, walked):
        detail = walked.steps[2].detail

        assert detail["minimum"] == 0
        assert detail["maximum"] == 255

    def test_the_largest_exponent_field_is_255(self, walked):
        assert walked.steps[3].detail["max_exponent_field"] == 255

    def test_exponent_255_is_reserved(self, walked):
        assert walked.steps[4].detail["reserved"] is True
        assert walked.steps[4].detail["reserved_field"] == 255

    def test_the_largest_finite_field_is_254(self, walked):
        assert walked.steps[5].detail["max_finite_exponent_field"] == 254

    def test_the_actual_exponent_is_127(self, walked):
        assert walked.steps[6].detail["unbiased_exponent"] == 127

    def test_the_fraction_is_127_over_128(self, walked):
        assert walked.steps[7].detail["fraction"] == "127/128"
        assert walked.steps[7].detail["mantissa_bits_string"] == "1111111"

    def test_the_significand_is_exactly_1_9921875(self, walked):
        detail = walked.steps[8].detail

        assert detail["significand_fraction"] == "255/128"
        assert detail["significand_decimal"] == "1.9921875"

    def test_the_value_is_torchs_maximum(self, walked):
        assert walked.value["value"] == torch.finfo(torch.bfloat16).max

    def test_the_exact_decimal_has_no_exponent_notation(self, walked):
        """The exact expansion of 255/128 * 2**127 is an integer."""

        exact = walked.value["exact"]

        assert exact == "338953138925153547590470800371487866880"
        assert int(exact) == 255 * 2**120

    def test_the_bit_pattern_is_sign_zero_exponent_254_mantissa_ones(
        self, walked
    ):
        pattern = walked.steps[11].detail["pattern"]

        assert pattern["sign_bits"] == "0"
        assert pattern["exponent_bits"] == "11111110"
        assert pattern["mantissa_bits"] == "1111111"
        assert pattern["grouped"] == "0 11111110 1111111"


class TestWhereTheFormatsDiverge:
    """Step five is the only place the derivation branches, so it is the
    only place a format's character shows."""

    def test_an_ieee_format_loses_a_binade(self):
        walked = derivations.derive(formats.float_format("fp32"), "max_finite")

        assert walked.steps[4].detail["reserved"] is True

    def test_e4m3_does_not(self):
        walked = derivations.derive(
            formats.float_format("fp8_e4m3"), "max_finite"
        )

        assert walked.steps[4].detail["reserved"] is False
        assert "448" in walked.steps[4].explanation

    def test_an_fnuz_format_uses_every_exponent(self):
        walked = derivations.derive(
            formats.float_format("fp8_e4m3fnuz"), "max_finite"
        )

        assert walked.steps[4].detail["reserved"] is False
        assert "0x80" in walked.steps[4].explanation

    def test_the_bias_derivation_names_the_fnuz_departure(self):
        plain = derivations.derive(
            formats.float_format("fp8_e4m3"), "exponent_bias"
        )

        fnuz = derivations.derive(
            formats.float_format("fp8_e4m3fnuz"), "exponent_bias"
        )

        assert plain.steps[3].detail["follows_ieee_rule"] is True
        assert fnuz.steps[3].detail["follows_ieee_rule"] is False


class TestDecodeAgainstTheAuthority:

    @pytest.mark.parametrize("spec", NARROW, ids=NARROW_IDS)
    def test_every_code_of_every_narrow_format(self, spec):
        """1,040 codes across the five narrow formats."""

        for code in range(spec.total_codes):

            walked = derivations.decode_derivation(spec, code)

            assert walked.verification["agrees"] is True

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    def test_a_code_outside_the_width_is_refused(self, spec):
        with pytest.raises(ValueError, match="is not a"):
            derivations.decode_derivation(spec, spec.total_codes)

        with pytest.raises(ValueError):
            derivations.decode_derivation(spec, -1)

    def test_a_subnormal_is_named_as_one(self):
        spec = formats.float_format("fp8_e4m3")

        walked = derivations.decode_derivation(spec, 1)

        assert any(
            step.detail.get("is_normal") is False for step in walked.steps
        )

        assert walked.value["value"] == spec.smallest_subnormal

    def test_negative_zero_is_distinguished_from_zero(self):
        spec = formats.float_format("fp8_e4m3")

        positive = derivations.decode_derivation(spec, 0x00)
        negative = derivations.decode_derivation(spec, 0x80)

        assert positive.value["special"] is None
        assert negative.value["special"] == "-0"

    def test_an_fnuz_nan_code_is_explained_as_such(self):
        spec = formats.float_format("fp8_e5m2fnuz")

        walked = derivations.decode_derivation(spec, 0x80)

        assert walked.value["special"] == "nan"
        assert "0x80" in walked.steps[-1].explanation


class TestEncodeAgainstTheAuthority:

    @pytest.mark.parametrize("spec", NARROW, ids=NARROW_IDS)
    def test_every_representable_value_round_trips(self, spec):
        for code in range(spec.total_codes):

            value = spec.decode(code)

            if not isinstance(value, float):
                continue

            walked = derivations.encode_derivation(spec, value)

            assert walked.verification["agrees"] is True

    @pytest.mark.parametrize("spec", NARROW, ids=NARROW_IDS)
    def test_every_midpoint_rounds_as_the_conversion_does(self, spec):
        """The ties, which is where a plausible-looking encoder goes wrong."""

        points = midpoints(spec)

        # E2M1 has eight distinct magnitudes and therefore seven midpoints;
        # the 8-bit formats have well over a hundred.
        assert len(points) >= 7

        for point in points:

            walked = derivations.encode_derivation(spec, point)

            assert walked.verification["agrees"] is True, point

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    def test_the_specials_encode_as_the_format_says(self, spec):
        for value in (0.0, -0.0, math.inf, -math.inf, math.nan):

            walked = derivations.encode_derivation(spec, value)

            assert walked.verification["agrees"] is True

    def test_e4m3_saturates_even_from_infinity(self):
        spec = formats.float_format("fp8_e4m3")

        walked = derivations.encode_derivation(spec, math.inf)

        assert walked.value["value"] == 448.0

    def test_e5m2_overflows_to_infinity_at_its_midpoint(self):
        spec = formats.float_format("fp8_e5m2")

        below = derivations.encode_derivation(spec, 61439.0)
        at = derivations.encode_derivation(spec, 61440.0)

        assert below.value["value"] == 57344.0
        assert at.value["special"] == "+infinity"

    @pytest.mark.parametrize(
        ("precision", "threshold"),
        [("fp8_e4m3fnuz", 248.0), ("fp8_e5m2fnuz", 61440.0)],
    )
    def test_an_fnuz_format_overflows_to_nan(self, precision, threshold):
        spec = formats.float_format(precision)

        below = derivations.encode_derivation(spec, threshold * 0.999)
        at = derivations.encode_derivation(spec, threshold)

        assert below.value["value"] == spec.max_finite
        assert at.value["special"] == "nan"

    @pytest.mark.parametrize("spec", NARROW, ids=NARROW_IDS)
    def test_underflow_rounds_to_zero(self, spec):
        walked = derivations.encode_derivation(
            spec, spec.smallest_subnormal / 4
        )

        assert walked.value["value"] == 0.0
        assert walked.verification["agrees"] is True

    def test_a_float64_source_is_rounded_as_the_kernel_rounds_it(self):
        """Deliberately double-rounded, to match the native conversion.

        Asserted rather than left implicit, because it is the one place the
        derivation could have been more accurate than the implementation and
        chose not to be.
        """
        spec = formats.float_format("fp8_e4m3")

        codec = Fp8Codec(spec.precision)

        for point in midpoints(spec)[:20]:

            just_below = point - point * 2**-40

            walked = derivations.encode_derivation(spec, just_below)

            payload = codec.encode(
                torch.tensor([just_below], dtype=torch.float32)
            )

            assert walked.value["value"] == codec.decode(payload).item()

    def test_the_error_step_reports_the_rounding_cost(self):
        spec = formats.float_format("fp8_e4m3")

        walked = derivations.encode_derivation(spec, 0.1)

        error_step = walked.steps[-1]

        assert error_step.title == "The rounding error"
        assert error_step.detail["error"]["value"] == pytest.approx(
            abs(0.1 - 0.1015625)
        )


class TestAssumptionsAndLimitationsAreStated:

    @pytest.mark.parametrize("spec", SPECS, ids=IDS)
    def test_every_derivation_states_its_assumptions(self, spec):
        for topic in TOPICS:

            walked = derivations.derive(spec, topic)

            assert walked.assumptions
            assert any("exact" in item for item in walked.assumptions)

    def test_fp64_warns_that_mps_cannot_hold_it(self):
        walked = derivations.derive(formats.float_format("fp64"), "max_finite")

        assert any("MPS" in item for item in walked.limitations)

    @pytest.mark.parametrize(
        "precision",
        ["fp8_e4m3", "fp8_e5m2", "fp8_e4m3fnuz", "fp8_e5m2fnuz"],
    )
    def test_an_fp8_derivation_refuses_to_imply_acceleration(self, precision):
        walked = derivations.derive(
            formats.float_format(precision), "max_finite"
        )

        assert any(
            "decoded to float32" in item for item in walked.limitations
        )

    def test_the_subnormal_derivation_warns_about_scaling(self):
        walked = derivations.derive(
            formats.float_format("fp8_e4m3"), "smallest_subnormal"
        )

        assert any("divided by the group" in item for item in walked.limitations)

    def test_available_topics_lists_what_needs_input(self):
        topics = {item["topic"]: item for item in derivations.available_topics()}

        assert topics["max_finite"]["needs_input"] is None
        assert topics["decode"]["needs_input"] == "code"
        assert topics["encode"]["needs_input"] == "value"
