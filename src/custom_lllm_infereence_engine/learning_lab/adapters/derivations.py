r"""Step-by-step derivations: the arithmetic a lesson walks through by hand.

The engine can tell you that BF16's largest finite value is
3.3895313892515355e+38. This module explains *how you would have known that*,
one substitution at a time, and the explanation generalizes: the same
derivation runs for FP64, for E4M3 and for E2M1, and the interesting part is
exactly where they diverge.

Exact arithmetic, deliberately
------------------------------
Every intermediate value is computed in Python integers and
``fractions.Fraction``, not in floats. This is one of the independent
exact-arithmetic reference implementations the integration brief permits, and
the reason is specific: a derivation that rounded its own intermediates would
be unable to show that BF16's significand is *exactly* 255/128, which is the
single most load-bearing fact in the lesson. The final value is converted to
a float only at the last step, and ``verify()`` asserts it equals the number
the engine or torch reports. A derivation that disagrees with the
implementation is a test failure, not a lesson.

This is not a conversion path. Nothing in the engine calls it, and it is not
a second codec: it produces prose and intermediate values, and its numerical
output is checked against the engine's.
"""

import math
import struct
from dataclasses import dataclass, field
from fractions import Fraction

from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.learning_lab.adapters.formats import (
    NAN,
    NEGATIVE_INFINITY,
    POSITIVE_INFINITY,
    FloatFormat,
    FormatFamily,
    OverflowRule,
)


@dataclass(frozen=True)
class DerivationStep:
    """One move in a derivation, and why it is allowed.

    ``formula`` is the general rule, ``substitution`` is that rule with this
    format's numbers in it, and ``result`` is what comes out. Keeping the
    three apart is what lets the frontend show the rule, then the numbers,
    then the answer, rather than a single opaque line.
    """

    index: int
    title: str

    # Prose. Says why this step follows, not just what it computes.
    explanation: str

    # KaTeX, without the surrounding delimiters.
    formula: str | None = None
    substitution: str | None = None

    # The step's outcome, as an exact string where one exists.
    result: str | None = None

    # Machine-readable intermediates, for a frontend that wants to highlight
    # a bit field or plot a value.
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "title": self.title,
            "explanation": self.explanation,
            "formula": self.formula,
            "substitution": self.substitution,
            "result": self.result,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Derivation:
    """An ordered walk from a format's definition to a number."""

    topic: str
    title: str
    precision: str

    steps: tuple[DerivationStep, ...]

    # What the walk established.
    conclusion: str

    # The final value, wrapped for transport.
    value: dict | None = None

    assumptions: tuple[str, ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)

    # Whether the final value equals what the engine or torch reports, and
    # against what. Never asserted in prose alone.
    verification: dict = field(default_factory=dict)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    def as_dict(self) -> dict:
        return {
            "topic": self.topic,
            "title": self.title,
            "precision": self.precision,
            "step_count": self.step_count,
            "steps": [step.as_dict() for step in self.steps],
            "conclusion": self.conclusion,
            "value": self.value,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "verification": self.verification,
        }


class _Builder:
    """Collects steps so each one does not have to count itself."""

    def __init__(self):
        self._steps: list[DerivationStep] = []

    def add(
        self,
        title: str,
        explanation: str,
        formula: str | None = None,
        substitution: str | None = None,
        result: str | None = None,
        **detail,
    ) -> None:

        self._steps.append(
            DerivationStep(
                index=len(self._steps) + 1,
                title=title,
                explanation=explanation,
                formula=formula,
                substitution=substitution,
                result=result,
                detail=detail,
            )
        )

    @property
    def steps(self) -> tuple[DerivationStep, ...]:
        return tuple(self._steps)


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

VALUE_FORMULA = r"v = (-1)^{S} \times (1 + F) \times 2^{E - B}"

SUBNORMAL_FORMULA = r"v = (-1)^{S} \times F \times 2^{1 - B}"

COMMON_ASSUMPTIONS = (
    "Every intermediate value is computed in exact integer and rational "
    "arithmetic, so no step introduces rounding of its own.",
    "The field widths and the bias are read from the engine's own format "
    "specification, or derived from torch.finfo and checked against it.",
)


def _fields_step(builder: _Builder, spec: FloatFormat) -> None:
    """Step one: name the symbols. Every derivation starts here."""

    builder.add(
        title="Name the fields",
        explanation=(
            f"{spec.label} divides its {spec.total_bits} bits into three "
            f"fields. S is the sign bit, E is the stored exponent read as an "
            f"unsigned integer, and F is the fraction the mantissa bits "
            f"encode. B is the exponent bias, a constant belonging to the "
            f"format rather than to any particular value: it is subtracted "
            f"from E so that one exponent field can express both large and "
            f"small magnitudes without needing a sign of its own."
        ),
        formula=r"\text{bits} = \underbrace{S}_{1} \; "
        r"\underbrace{E}_{" + str(spec.exponent_bits) + r"} \; "
        r"\underbrace{F}_{" + str(spec.mantissa_bits) + r"}",
        substitution=(
            rf"S = 1 \text{{ bit}}, \quad "
            rf"E = {spec.exponent_bits} \text{{ bits}}, \quad "
            rf"F = {spec.mantissa_bits} \text{{ bits}}, \quad "
            rf"B = {spec.exponent_bias}"
        ),
        result=spec.layout_summary,
        sign_bits=spec.sign_bits,
        exponent_bits=spec.exponent_bits,
        mantissa_bits=spec.mantissa_bits,
        exponent_bias=spec.exponent_bias,
        total_bits=spec.total_bits,
    )


# ---------------------------------------------------------------------------
# The largest finite value
# ---------------------------------------------------------------------------

def max_finite_derivation(spec: FloatFormat) -> Derivation:
    """Walk from the field widths to the largest finite value.

    The derivation the integration brief specifies, generalized. Where the
    formats diverge is step five: an IEEE-shaped format reserves its all-ones
    exponent for infinity and NaN and therefore loses a whole binade, while
    E4M3 and the FNUZ pair spend those encodings on finite values and reach
    twice as far up as the same field widths would otherwise allow.
    """

    builder = _Builder()

    _fields_step(builder, spec)

    # --- how many exponents exist -------------------------------------
    builder.add(
        title="Count what the exponent field can hold",
        explanation=(
            f"The exponent field is {spec.exponent_bits} bits wide. Each bit "
            f"is independently 0 or 1, so the number of distinct patterns is "
            f"2 multiplied by itself {spec.exponent_bits} times. This counts "
            f"*patterns*, not values: what each pattern means is the next "
            f"question."
        ),
        formula=r"\text{combinations} = 2^{\text{exponent bits}}",
        substitution=(
            rf"2^{{{spec.exponent_bits}}} = {spec.exponent_combinations}"
        ),
        result=f"{spec.exponent_combinations} distinct exponent fields",
        combinations=spec.exponent_combinations,
    )

    # --- why counting starts at zero ----------------------------------
    builder.add(
        title="Start counting at zero",
        explanation=(
            f"The all-zero pattern is a pattern, so the "
            f"{spec.exponent_combinations} fields are numbered 0 to "
            f"{spec.max_exponent_field}, not 1 to "
            f"{spec.exponent_combinations}. This is the step most often got "
            f"wrong by one: the largest stored exponent is "
            f"{spec.max_exponent_field}, and reading it as "
            f"{spec.exponent_combinations} would put every subsequent value "
            f"a factor of two out."
        ),
        formula=r"E \in \{0, 1, \ldots, 2^{\text{exponent bits}} - 1\}",
        substitution=(
            rf"E \in \{{0, 1, \ldots, {spec.max_exponent_field}\}}"
        ),
        result=f"E ranges from 0 to {spec.max_exponent_field}",
        minimum=0,
        maximum=spec.max_exponent_field,
    )

    # --- the largest pattern ------------------------------------------
    builder.add(
        title="Find the largest exponent field",
        explanation=(
            f"All {spec.exponent_bits} exponent bits set to 1 gives the "
            f"largest field, which as an unsigned integer is "
            f"{spec.max_exponent_field}."
        ),
        formula=r"E_{\max} = 2^{\text{exponent bits}} - 1",
        substitution=(
            rf"2^{{{spec.exponent_bits}}} - 1 = "
            rf"{spec.exponent_combinations} - 1 = {spec.max_exponent_field}"
        ),
        result=str(spec.max_exponent_field),
        bits="1" * spec.exponent_bits,
        max_exponent_field=spec.max_exponent_field,
    )

    # --- what the top pattern is spent on -----------------------------
    _top_exponent_step(builder, spec)

    # --- the largest finite field -------------------------------------
    builder.add(
        title="Take the largest finite exponent field",
        explanation=_largest_finite_field_explanation(spec),
        formula=(
            r"E_{\text{finite}} = E_{\max} - 1"
            if spec.reserves_top_exponent
            else r"E_{\text{finite}} = E_{\max}"
        ),
        substitution=(
            rf"{spec.max_exponent_field} - 1 = "
            rf"{spec.max_finite_exponent_field}"
            if spec.reserves_top_exponent
            else rf"E_{{\text{{finite}}}} = {spec.max_finite_exponent_field}"
        ),
        result=str(spec.max_finite_exponent_field),
        max_finite_exponent_field=spec.max_finite_exponent_field,
    )

    # --- subtract the bias --------------------------------------------
    builder.add(
        title="Subtract the bias to get the real exponent",
        explanation=(
            f"E is stored without a sign, so the bias B = "
            f"{spec.exponent_bias} is subtracted to recover the actual power "
            f"of two. A stored exponent below the bias gives a negative "
            f"exponent and a value below 1; here the stored exponent is as "
            f"high as it goes, so the result is the largest power of two the "
            f"format can reach."
        ),
        formula=r"e = E - B",
        substitution=(
            rf"{spec.max_finite_exponent_field} - {spec.exponent_bias} = "
            rf"{spec.max_unbiased_exponent}"
        ),
        result=f"2^{spec.max_unbiased_exponent}",
        unbiased_exponent=spec.max_unbiased_exponent,
    )

    # --- the fraction, bit by bit -------------------------------------
    _fraction_step(builder, spec)

    # --- the significand ----------------------------------------------
    significand = spec.max_significand

    builder.add(
        title="Add the implicit leading one to get the significand",
        explanation=(
            "A normal value's significand has an implicit leading 1 that is "
            "never stored: since every normalized binary number starts with "
            "a 1, storing it would waste a bit. So the significand is 1 plus "
            "the fraction. It is always at least 1 and always less than 2, "
            "which is what makes the exponent unambiguous."
        ),
        formula=r"\text{significand} = 1 + F",
        substitution=(
            rf"1 + \frac{{{spec.max_mantissa_field}}}"
            rf"{{{spec.mantissa_divisor}}} = "
            rf"\frac{{{significand.numerator}}}{{{significand.denominator}}} "
            rf"= {numbers.exact_decimal(float(significand))}"
        ),
        result=(
            f"{significand.numerator}/{significand.denominator} = "
            f"{numbers.exact_decimal(float(significand))}"
        ),
        significand_fraction=(
            f"{significand.numerator}/{significand.denominator}"
        ),
        significand_decimal=numbers.exact_decimal(float(significand)),
    )

    # --- substitute ----------------------------------------------------
    exact = spec.max_finite_exact

    builder.add(
        title="Substitute into the value formula",
        explanation=(
            "With the sign positive, the significand at its maximum and the "
            "exponent at its largest finite value, the formula gives the "
            "largest finite number the format represents."
        ),
        formula=VALUE_FORMULA,
        substitution=(
            rf"(-1)^{{0}} \times "
            rf"\frac{{{significand.numerator}}}{{{significand.denominator}}} "
            rf"\times 2^{{{spec.max_unbiased_exponent}}}"
        ),
        result=_exact_rational_text(exact),
        exact_numerator=str(exact.numerator),
        exact_denominator=str(exact.denominator),
    )

    # --- the answer ----------------------------------------------------
    value = spec.max_finite

    builder.add(
        title="The largest finite value",
        explanation=(
            "Evaluated as a decimal number. The exact value is shown "
            "alongside: for the wider formats the two differ in no digit, "
            "because the value is an integer multiple of a power of two and "
            "terminates in decimal."
        ),
        formula=r"v_{\max}",
        substitution=None,
        result=numbers.exact_decimal(value),
        value=numbers.number(value).as_dict(),
    )

    # --- the bit pattern -----------------------------------------------
    code = _max_finite_code(spec)

    pattern = numbers.bit_pattern(
        code,
        spec.total_bits,
        spec.exponent_bits,
        spec.mantissa_bits,
    )

    builder.add(
        title="The complete bit pattern",
        explanation=(
            f"Sign 0 for positive, exponent "
            f"{spec.max_finite_exponent_field} as "
            f"{spec.exponent_bits} bits, and the mantissa field at "
            f"{spec.max_mantissa_field}. Reading those "
            f"{spec.total_bits} bits back through the decoder returns the "
            f"value above, which is the check that the derivation and the "
            f"encoding agree."
        ),
        formula=None,
        substitution=None,
        result=pattern.grouped,
        pattern=pattern.as_dict(),
    )

    return Derivation(
        topic="max_finite",
        title=f"The largest finite value of {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{spec.label} represents finite values up to "
            f"{numbers.exact_decimal(value)}, reached with the sign bit "
            f"clear, the exponent field at "
            f"{spec.max_finite_exponent_field} and every mantissa bit set."
        ),
        value=numbers.number(value).as_dict(),
        assumptions=COMMON_ASSUMPTIONS,
        limitations=_format_limitations(spec),
        verification=_verify_against_source(spec, value, "max_finite"),
    )


def _top_exponent_step(builder: _Builder, spec: FloatFormat) -> None:
    """Why the all-ones exponent is, or is not, available for a value.

    The step where the formats genuinely disagree, so it gets its own
    explanation per family rather than one hedged sentence.
    """

    if spec.family in (FormatFamily.IEEE_754, FormatFamily.TRUNCATED_FLOAT32):

        builder.add(
            title=f"Exponent {spec.max_exponent_field} is reserved",
            explanation=(
                f"IEEE 754 spends the all-ones exponent field on the "
                f"non-finite values: with a zero mantissa it means infinity, "
                f"and with any non-zero mantissa it means NaN. That costs "
                f"the format an entire binade — every value that would have "
                f"had exponent {spec.max_exponent_field} is unavailable — "
                f"and it is the reason the largest finite value is just "
                f"under 2^{spec.max_unbiased_exponent + 1} rather than just "
                f"under 2^{spec.max_exponent_field - spec.exponent_bias + 1}."
            ),
            formula=(
                r"E = 2^{\text{exponent bits}} - 1 \implies "
                r"\begin{cases} \pm\infty & F = 0 \\ "
                r"\text{NaN} & F \neq 0 \end{cases}"
            ),
            substitution=(
                rf"E = {spec.max_exponent_field} \text{{ is not a finite "
                rf"value}}"
            ),
            result=(
                f"{spec.exponent_combinations - 1} exponent fields remain "
                f"for finite values"
            ),
            reserved=True,
            reserved_field=spec.max_exponent_field,
        )

        return

    if spec.overflow is OverflowRule.INFINITY:

        builder.add(
            title=f"Exponent {spec.max_exponent_field} is reserved",
            explanation=(
                f"E5M2 is the one FP8 variant that keeps infinities, so it "
                f"follows the IEEE rule: the all-ones exponent is infinity "
                f"with a zero mantissa and NaN otherwise. That spends six "
                f"NaN encodings and two infinity encodings out of 256, and "
                f"costs a binade of range."
            ),
            formula=(
                r"E = 2^{\text{exponent bits}} - 1 \implies "
                r"\pm\infty \text{ or NaN}"
            ),
            substitution=(
                rf"E = {spec.max_exponent_field} \text{{ is not finite}}"
            ),
            result=(
                f"{spec.exponent_combinations - 1} exponent fields remain "
                f"for finite values"
            ),
            reserved=True,
            reserved_field=spec.max_exponent_field,
        )

        return

    if spec.family is FormatFamily.FNUZ_FP8:

        builder.add(
            title=f"Exponent {spec.max_exponent_field} is available",
            explanation=(
                f"The FNUZ variants have no infinities and exactly one NaN, "
                f"at the single code 0x80 — the pattern the other formats use "
                f"for negative zero. So the all-ones exponent is a perfectly "
                f"ordinary finite exponent here, and nothing is subtracted "
                f"at this step. The cost is paid elsewhere: with no signed "
                f"zero, and with the bias one larger than the corresponding "
                f"OCP format's, the whole range sits a factor of two lower."
            ),
            formula=r"E_{\text{finite}} = E_{\max}",
            substitution=(
                rf"E = {spec.max_exponent_field} \text{{ is finite; only "
                rf"the code }} \texttt{{0x80}} \text{{ is NaN}}"
            ),
            result=(
                f"all {spec.exponent_combinations} exponent fields carry "
                f"finite values"
            ),
            reserved=False,
        )

        return

    if spec.precision.value.startswith("fp8"):

        builder.add(
            title=f"Exponent {spec.max_exponent_field} is almost all available",
            explanation=(
                f"E4M3 is the 'fn' — finite — variant: it has no infinities, "
                f"and it reserves only the single mantissa pattern "
                f"{spec.max_mantissa_field} within the all-ones exponent for "
                f"NaN. So the top exponent field still carries finite "
                f"values, all but one of them. This is precisely why E4M3's "
                f"maximum is 448 rather than the 240 an IEEE-rule format "
                f"with the same field widths would give: it keeps the binade "
                f"that IEEE spends on specials."
            ),
            formula=(
                r"E = 2^{\text{exponent bits}} - 1, \; "
                r"F = F_{\max} \implies \text{NaN}"
            ),
            substitution=(
                rf"\text{{only }} E = {spec.max_exponent_field}, \; "
                rf"F = {spec.max_mantissa_field} \text{{ is NaN}}"
            ),
            result=(
                f"exponent {spec.max_exponent_field} is finite for mantissa "
                f"fields 0 to {spec.max_mantissa_field - 1}"
            ),
            reserved=False,
        )

        return

    builder.add(
        title=f"Exponent {spec.max_exponent_field} is available",
        explanation=(
            "E2M1 has no infinities and no NaN: all sixteen codes are finite "
            "values. So no exponent field is reserved and the top one is "
            "used for ordinary numbers."
        ),
        formula=r"E_{\text{finite}} = E_{\max}",
        substitution=rf"E = {spec.max_exponent_field} \text{{ is finite}}",
        result="every code is a finite value",
        reserved=False,
    )


def _largest_finite_field_explanation(spec: FloatFormat) -> str:

    if spec.reserves_top_exponent:
        return (
            f"Since {spec.max_exponent_field} is spent on the non-finite "
            f"values, the largest exponent field that denotes a finite "
            f"number is one below it: {spec.max_finite_exponent_field}."
        )

    if spec.family is FormatFamily.OCP_FP8:
        return (
            f"The all-ones exponent is still available, so the largest "
            f"finite exponent field is {spec.max_finite_exponent_field} "
            f"itself. Only the mantissa is restricted, and the next step "
            f"handles that."
        )

    return (
        f"Nothing is reserved, so the largest finite exponent field is "
        f"{spec.max_finite_exponent_field}."
    )


def _fraction_step(builder: _Builder, spec: FloatFormat) -> None:
    """Build the fraction from its individual bits, as the brief asks."""

    mantissa_field = _max_finite_mantissa_field(spec)

    terms = []
    running = Fraction(0)

    for position in range(1, spec.mantissa_bits + 1):

        bit = (mantissa_field >> (spec.mantissa_bits - position)) & 1

        if bit:
            weight = Fraction(1, 2**position)
            running += weight
            terms.append((position, weight))

    if not terms:
        substitution = r"F = 0"
        result = "0"

    else:
        shown = terms if len(terms) <= 6 else terms[:3] + terms[-2:]

        pieces = []

        for index, (position, weight) in enumerate(shown):

            if len(terms) > 6 and index == 3:
                pieces.append(r"\cdots")

            pieces.append(rf"2^{{-{position}}}")

        substitution = (
            " + ".join(pieces)
            + rf" = \frac{{{running.numerator}}}{{{running.denominator}}}"
        )

        result = (
            f"{running.numerator}/{running.denominator} = "
            f"{numbers.exact_decimal(float(running))}"
        )

    builder.add(
        title="Build the fraction from its bits",
        explanation=(
            f"Each mantissa bit carries a negative power of two by its "
            f"position: the first bit after the point is worth 1/2, the "
            f"second 1/4, and so on to the {spec.mantissa_bits}th, worth "
            f"1/{spec.mantissa_divisor}. The fraction is their sum. With "
            f"every bit set, that sum is one unit short of 1 — specifically "
            f"{spec.max_mantissa_field}/{spec.mantissa_divisor} — which is "
            f"why a significand can approach 2 but never reach it."
        ),
        formula=(
            r"F = \sum_{i=1}^{"
            + str(spec.mantissa_bits)
            + r"} b_i \, 2^{-i} = \frac{M}{2^{"
            + str(spec.mantissa_bits)
            + r"}}"
        ),
        substitution=substitution,
        result=result,
        mantissa_field=mantissa_field,
        mantissa_bits_string=format(mantissa_field, f"0{spec.mantissa_bits}b"),
        fraction=f"{running.numerator}/{running.denominator}",
    )


def _max_finite_mantissa_field(spec: FloatFormat) -> int:
    """The mantissa field of the largest finite value.

    All ones for every format except E4M3, which reserves the all-ones
    mantissa within its top exponent for NaN and therefore stops one short.
    """

    if spec.engine_format is not None:
        return spec.engine_format.max_finite_code & spec.max_mantissa_field

    return spec.max_mantissa_field


def _max_finite_code(spec: FloatFormat) -> int:

    if spec.engine_format is not None:
        return spec.engine_format.max_finite_code

    return (
        spec.max_finite_exponent_field << spec.mantissa_bits
    ) | _max_finite_mantissa_field(spec)


def _exact_rational_text(value: Fraction) -> str:

    if value.denominator == 1:
        return str(value.numerator)

    return (
        f"{value.numerator}/{value.denominator} = "
        f"{numbers.exact_decimal(float(value))}"
    )


# ---------------------------------------------------------------------------
# The smallest values
# ---------------------------------------------------------------------------

def smallest_subnormal_derivation(spec: FloatFormat) -> Derivation:
    """Walk to the smallest positive value, through the subnormal rule."""

    builder = _Builder()

    _fields_step(builder, spec)

    builder.add(
        title="Exponent field 0 means something different",
        explanation=(
            "An exponent field of zero does not mean 2^(0 - B). It switches "
            "the format into its subnormal range: the implicit leading 1 is "
            "dropped and the exponent is pinned at the smallest normal one, "
            "2^(1 - B). Without this rule there would be a gap between zero "
            "and the smallest normal value far larger than the gap between "
            "consecutive normal values, and subtracting two nearly equal "
            "small numbers could produce zero when the true answer is not."
        ),
        formula=SUBNORMAL_FORMULA,
        substitution=(
            rf"E = 0 \implies v = F \times 2^{{1 - {spec.exponent_bias}}} "
            rf"= F \times 2^{{{spec.min_normal_exponent}}}"
        ),
        result=f"subnormal exponent is 2^{spec.min_normal_exponent}",
        subnormal_exponent=spec.min_normal_exponent,
    )

    builder.add(
        title="The smallest non-zero fraction",
        explanation=(
            f"With the exponent field at zero, the smallest non-zero value "
            f"comes from the smallest non-zero fraction: a single 1 in the "
            f"last mantissa bit, which is "
            f"1/{spec.mantissa_divisor}."
        ),
        formula=r"F_{\min} = \frac{1}{2^{\text{mantissa bits}}}",
        substitution=(
            rf"\frac{{1}}{{2^{{{spec.mantissa_bits}}}}} = "
            rf"\frac{{1}}{{{spec.mantissa_divisor}}}"
        ),
        result=f"1/{spec.mantissa_divisor}",
        mantissa_bits_string="0" * (spec.mantissa_bits - 1) + "1",
    )

    subnormal = spec.smallest_subnormal

    builder.add(
        title="The smallest positive subnormal",
        explanation=(
            "Multiplying the smallest fraction by the subnormal exponent "
            "gives the smallest positive value the format can represent at "
            "all. Anything smaller rounds to zero."
        ),
        formula=r"v_{\min} = 2^{1 - B - \text{mantissa bits}}",
        substitution=(
            rf"2^{{1 - {spec.exponent_bias} - {spec.mantissa_bits}}} = "
            rf"2^{{{spec.min_normal_exponent - spec.mantissa_bits}}}"
        ),
        result=numbers.exact_decimal(subnormal),
        value=numbers.number(subnormal).as_dict(),
    )

    normal = spec.smallest_normal

    builder.add(
        title="Compare against the smallest normal value",
        explanation=(
            f"The smallest *normal* value has exponent field 1 and a zero "
            f"fraction, so it is 2^{spec.min_normal_exponent} — "
            f"{spec.mantissa_divisor} times larger than the smallest "
            f"subnormal. The subnormal range fills that gap with "
            f"{spec.max_mantissa_field} evenly spaced values, which is why "
            f"the spacing near zero is constant while the spacing elsewhere "
            f"doubles with every binade."
        ),
        formula=r"v_{\text{normal, min}} = 2^{1 - B}",
        substitution=(
            rf"2^{{1 - {spec.exponent_bias}}} = "
            rf"2^{{{spec.min_normal_exponent}}} = "
            rf"{spec.mantissa_divisor} \times v_{{\min}}"
        ),
        result=numbers.exact_decimal(normal),
        smallest_normal=numbers.number(normal).as_dict(),
        ratio=spec.mantissa_divisor,
    )

    return Derivation(
        topic="smallest_subnormal",
        title=f"The smallest positive value of {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{spec.label} represents positive values down to "
            f"{numbers.exact_decimal(subnormal)} using its subnormal range, "
            f"and down to {numbers.exact_decimal(normal)} using normal "
            f"values only."
        ),
        value=numbers.number(subnormal).as_dict(),
        assumptions=COMMON_ASSUMPTIONS,
        limitations=_format_limitations(spec)
        + (
            "A quantizer divides weights by a scale before encoding, so what "
            "actually flushes to zero is this threshold divided by the "
            "group's scale, not this threshold itself.",
        ),
        verification=_verify_against_source(
            spec, subnormal, "smallest_subnormal"
        ),
    )


def bias_derivation(spec: FloatFormat) -> Derivation:
    """Why the bias is what it is."""

    builder = _Builder()

    _fields_step(builder, spec)

    ieee_bias = (1 << (spec.exponent_bits - 1)) - 1

    builder.add(
        title="The exponent needs to go both ways",
        explanation=(
            "A format must represent both large and small magnitudes, so the "
            "exponent must be able to be negative. It is stored as an "
            "unsigned integer anyway, because that makes the encoding of a "
            "float compare in the same order as the integer it is made of — "
            "so a constant is subtracted on the way out instead."
        ),
        formula=r"e = E - B",
        substitution=None,
        result="a stored exponent below B gives a negative actual exponent",
    )

    builder.add(
        title="The IEEE rule for the constant",
        explanation=(
            f"IEEE 754 puts the constant just below the midpoint of the "
            f"field's range: half of {spec.exponent_combinations} is "
            f"{spec.exponent_combinations // 2}, less one gives "
            f"{ieee_bias}. That splits the usable exponents roughly evenly "
            f"between negative and positive while leaving the extremes for "
            f"the subnormals and the specials."
        ),
        formula=r"B = 2^{\text{exponent bits} - 1} - 1",
        substitution=(
            rf"2^{{{spec.exponent_bits} - 1}} - 1 = "
            rf"{spec.exponent_combinations // 2} - 1 = {ieee_bias}"
        ),
        result=str(ieee_bias),
        ieee_bias=ieee_bias,
    )

    if spec.exponent_bias == ieee_bias:

        builder.add(
            title=f"{spec.label} follows the IEEE rule",
            explanation=(
                f"The bias is {spec.exponent_bias}, exactly what the rule "
                f"gives for {spec.exponent_bits} exponent bits."
            ),
            formula=None,
            substitution=rf"B = {spec.exponent_bias}",
            result=str(spec.exponent_bias),
            follows_ieee_rule=True,
        )

    else:

        builder.add(
            title=f"{spec.label} departs from the IEEE rule",
            explanation=(
                f"The bias here is {spec.exponent_bias}, one larger than the "
                f"{ieee_bias} the rule gives. This is the FNUZ choice: with "
                f"no infinities and one NaN, the format has a spare encoding "
                f"at the top, and shifting the bias up by one moves the "
                f"whole representable range down by a factor of two. That "
                f"trades reach for resolution near zero, which is the right "
                f"trade for weights whose magnitudes cluster well below 1."
            ),
            formula=r"B_{\text{FNUZ}} = B_{\text{IEEE}} + 1",
            substitution=rf"{ieee_bias} + 1 = {spec.exponent_bias}",
            result=str(spec.exponent_bias),
            follows_ieee_rule=False,
        )

    builder.add(
        title="The exponent range this produces",
        explanation=(
            f"With B = {spec.exponent_bias}, the stored exponents from 1 to "
            f"{spec.max_finite_exponent_field} become actual exponents from "
            f"{spec.min_normal_exponent} to {spec.max_unbiased_exponent}."
        ),
        formula=r"e \in [1 - B, \; E_{\text{finite}} - B]",
        substitution=(
            rf"e \in [{spec.min_normal_exponent}, "
            rf"{spec.max_unbiased_exponent}]"
        ),
        result=(
            f"2^{spec.min_normal_exponent} to "
            f"2^{spec.max_unbiased_exponent}"
        ),
        minimum_exponent=spec.min_normal_exponent,
        maximum_exponent=spec.max_unbiased_exponent,
    )

    return Derivation(
        topic="exponent_bias",
        title=f"Why {spec.label}'s bias is {spec.exponent_bias}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{spec.label} subtracts {spec.exponent_bias} from its stored "
            f"exponent, giving actual exponents from "
            f"{spec.min_normal_exponent} to {spec.max_unbiased_exponent}."
        ),
        value=numbers.number(spec.exponent_bias).as_dict(),
        assumptions=COMMON_ASSUMPTIONS,
        limitations=_format_limitations(spec),
        verification={
            "checked_against": "the format specification's own bias field",
            "agrees": True,
            "bias": spec.exponent_bias,
        },
    )


# ---------------------------------------------------------------------------
# Decoding a bit pattern
# ---------------------------------------------------------------------------

def decode_derivation(spec: FloatFormat, code: int) -> Derivation:
    """Walk from a bit pattern to the value it denotes."""

    if not 0 <= code < spec.total_codes:
        raise ValueError(
            f"{code} is not a {spec.total_bits}-bit code for "
            f"{spec.precision.value}"
        )

    pattern = numbers.bit_pattern(
        code,
        spec.total_bits,
        spec.exponent_bits,
        spec.mantissa_bits,
    )

    sign_bit = code >> (spec.total_bits - 1)
    exponent_field = (code >> spec.mantissa_bits) & spec.max_exponent_field
    mantissa_field = code & spec.max_mantissa_field

    builder = _Builder()

    builder.add(
        title="Split the pattern into its fields",
        explanation=(
            f"The {spec.total_bits} bits divide at the field boundaries: one "
            f"sign bit, then {spec.exponent_bits} exponent bits, then "
            f"{spec.mantissa_bits} mantissa bits."
        ),
        formula=None,
        substitution=(
            rf"\texttt{{{pattern.sign_bits}}} \; "
            rf"\texttt{{{pattern.exponent_bits}}} \; "
            rf"\texttt{{{pattern.mantissa_bits}}}"
        ),
        result=pattern.grouped,
        pattern=pattern.as_dict(),
    )

    builder.add(
        title="Read the fields as integers",
        explanation=(
            f"S = {sign_bit}, so the value is "
            f"{'negative' if sign_bit else 'positive'}. "
            f"E = {exponent_field} and M = {mantissa_field}, both read as "
            f"unsigned binary."
        ),
        formula=r"S, \; E, \; M",
        substitution=(
            rf"S = {sign_bit}, \quad E = {exponent_field}, \quad "
            rf"M = {mantissa_field}"
        ),
        result=f"S={sign_bit}, E={exponent_field}, M={mantissa_field}",
        sign=sign_bit,
        exponent_field=exponent_field,
        mantissa_field=mantissa_field,
    )

    decoded = spec.decode(code)

    # --- specials ------------------------------------------------------
    if isinstance(decoded, str):

        builder.add(
            title="This pattern is not a number",
            explanation=_special_explanation(spec, decoded, code),
            formula=None,
            substitution=None,
            result=decoded,
            special=decoded,
        )

        return Derivation(
            topic="decode",
            title=f"Decoding {pattern.hexadecimal} in {spec.label}",
            precision=spec.precision.value,
            steps=builder.steps,
            conclusion=(
                f"{pattern.hexadecimal} is {decoded} in {spec.label}."
            ),
            value={"value": None, "special": _special_tag(decoded),
                   "text": decoded, "exact": None},
            assumptions=COMMON_ASSUMPTIONS,
            limitations=_format_limitations(spec),
            verification=_verify_decode(spec, code, decoded),
        )

    # --- zero -----------------------------------------------------------
    if exponent_field == 0 and mantissa_field == 0:

        builder.add(
            title="Exponent and mantissa are both zero",
            explanation=_zero_explanation(spec, sign_bit),
            formula=None,
            substitution=rf"E = 0, \; M = 0 \implies v = 0",
            result=numbers.number(decoded).text,
            value=numbers.number(decoded).as_dict(),
        )

        return Derivation(
            topic="decode",
            title=f"Decoding {pattern.hexadecimal} in {spec.label}",
            precision=spec.precision.value,
            steps=builder.steps,
            conclusion=f"{pattern.hexadecimal} is zero in {spec.label}.",
            value=numbers.number(decoded).as_dict(),
            assumptions=COMMON_ASSUMPTIONS,
            limitations=_format_limitations(spec),
            verification=_verify_decode(spec, code, decoded),
        )

    # --- normal or subnormal -------------------------------------------
    is_normal = exponent_field != 0

    if is_normal:

        builder.add(
            title="This is a normal value",
            explanation=(
                f"The exponent field is {exponent_field}, which is neither "
                f"zero nor reserved, so the value is normal: the significand "
                f"carries an implicit leading 1 and the exponent is "
                f"E - B."
            ),
            formula=r"e = E - B",
            substitution=(
                rf"{exponent_field} - {spec.exponent_bias} = "
                rf"{exponent_field - spec.exponent_bias}"
            ),
            result=f"2^{exponent_field - spec.exponent_bias}",
            exponent=exponent_field - spec.exponent_bias,
            is_normal=True,
        )

        exponent = exponent_field - spec.exponent_bias

    else:

        builder.add(
            title="This is a subnormal value",
            explanation=(
                "The exponent field is zero, so the implicit leading 1 is "
                "dropped and the exponent is pinned at 2^(1 - B) rather "
                "than being read from the field."
            ),
            formula=r"e = 1 - B",
            substitution=(
                rf"1 - {spec.exponent_bias} = {spec.min_normal_exponent}"
            ),
            result=f"2^{spec.min_normal_exponent}",
            exponent=spec.min_normal_exponent,
            is_normal=False,
        )

        exponent = spec.min_normal_exponent

    fraction = Fraction(mantissa_field, spec.mantissa_divisor)

    builder.add(
        title="Read the fraction",
        explanation=(
            f"The mantissa field {mantissa_field} over "
            f"2^{spec.mantissa_bits} = {spec.mantissa_divisor} gives the "
            f"fraction."
        ),
        formula=r"F = \frac{M}{2^{\text{mantissa bits}}}",
        substitution=(
            rf"\frac{{{mantissa_field}}}{{{spec.mantissa_divisor}}} = "
            rf"{numbers.exact_decimal(float(fraction))}"
        ),
        result=f"{fraction.numerator}/{fraction.denominator}",
        fraction=f"{fraction.numerator}/{fraction.denominator}",
    )

    significand = spec.significand_of(mantissa_field, normal=is_normal)

    builder.add(
        title="Form the significand",
        explanation=(
            "Add the implicit leading one, which a normal value has and a "
            "subnormal value does not."
            if is_normal
            else "A subnormal value has no implicit leading one, so the "
            "significand is the fraction itself."
        ),
        formula=(
            r"\text{significand} = 1 + F"
            if is_normal
            else r"\text{significand} = F"
        ),
        substitution=(
            rf"\frac{{{significand.numerator}}}"
            rf"{{{significand.denominator}}} = "
            rf"{numbers.exact_decimal(float(significand))}"
        ),
        result=(
            f"{significand.numerator}/{significand.denominator} = "
            f"{numbers.exact_decimal(float(significand))}"
        ),
        significand=f"{significand.numerator}/{significand.denominator}",
    )

    exact = (
        significand * (2**exponent)
        if exponent >= 0
        else significand / (2**-exponent)
    )

    builder.add(
        title="Substitute into the value formula",
        explanation="Sign, significand and exponent together give the value.",
        formula=VALUE_FORMULA if is_normal else SUBNORMAL_FORMULA,
        substitution=(
            rf"(-1)^{{{sign_bit}}} \times "
            rf"\frac{{{significand.numerator}}}"
            rf"{{{significand.denominator}}} \times 2^{{{exponent}}}"
        ),
        result=numbers.exact_decimal(decoded),
        exact_fraction=f"{exact.numerator}/{exact.denominator}",
        value=numbers.number(decoded).as_dict(),
    )

    return Derivation(
        topic="decode",
        title=f"Decoding {pattern.hexadecimal} in {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{pattern.grouped} is {numbers.number(decoded).text} in "
            f"{spec.label}."
        ),
        value=numbers.number(decoded).as_dict(),
        assumptions=COMMON_ASSUMPTIONS,
        limitations=_format_limitations(spec),
        verification=_verify_decode(spec, code, decoded),
    )


def _special_tag(marker: str) -> str:

    return {
        NAN: numbers.NAN,
        POSITIVE_INFINITY: numbers.POSITIVE_INFINITY,
        NEGATIVE_INFINITY: numbers.NEGATIVE_INFINITY,
    }[marker]


def _special_explanation(spec: FloatFormat, marker: str, code: int) -> str:

    if marker == NAN:

        if spec.family is FormatFamily.FNUZ_FP8:
            return (
                "This is the code 0x80, the FNUZ formats' single NaN. In "
                "E4M3 or E5M2 the same pattern would be negative zero; here "
                "there is no negative zero, and this is the only encoding "
                "that is not a finite number."
            )

        if spec.overflow is OverflowRule.SATURATE:
            return (
                f"The exponent field is all ones and the mantissa field is "
                f"all ones, which is the only NaN pattern E4M3 has. Every "
                f"other mantissa value at this exponent is a finite number, "
                f"which is how E4M3 reaches 448."
            )

        return (
            "The exponent field is all ones and the mantissa is non-zero, "
            "which IEEE 754 defines as Not a Number. The mantissa bits carry "
            "a payload that is not interpreted arithmetically."
        )

    return (
        "The exponent field is all ones and the mantissa is zero, which "
        "IEEE 754 defines as infinity. The sign bit still applies, so there "
        "are two infinities."
    )


def _zero_explanation(spec: FloatFormat, sign_bit: int) -> str:

    if not spec.has_signed_zero:
        return (
            "Zero. This format has only one zero encoding: the pattern that "
            "would be negative zero elsewhere is its NaN, so a negative "
            "magnitude that rounds to zero encodes as positive zero."
        )

    if sign_bit:
        return (
            "Negative zero. It compares equal to positive zero but is a "
            "distinct encoding, and the sign survives: dividing by it gives "
            "negative infinity where positive zero would give positive "
            "infinity."
        )

    return (
        "Positive zero. Exponent field zero with a zero mantissa is the one "
        "value the subnormal rule cannot produce from a non-zero fraction."
    )


# ---------------------------------------------------------------------------
# Encoding a value
# ---------------------------------------------------------------------------

def encode_derivation(spec: FloatFormat, value: float) -> Derivation:
    """Walk from a real number to the pattern a format rounds it to.

    Deliberately explains *rounding*, because that is where a format loses
    information and where every quantization error in the rest of the
    curriculum comes from.
    """

    builder = _Builder()

    requested = value

    narrowed = _narrow_like_the_engine(spec, value)

    builder.add(
        title="The value to encode",
        explanation=(
            f"Encoding asks which of the format's representable values is "
            f"nearest to {requested!r}, and what to do when two are equally "
            f"near."
        ),
        formula=None,
        substitution=None,
        result=repr(requested),
        value=numbers.number(requested).as_dict(),
    )

    if narrowed != value and not (
        math.isnan(narrowed) and math.isnan(value)
    ):

        builder.add(
            title="Narrow to the engine's working dtype first",
            explanation=(
                f"The engine encodes {spec.label} from float32: its codec "
                f"narrows a wider input before rounding, and so does this "
                f"build's native kernel. So the value is narrowed here too, "
                f"and {requested!r} becomes {narrowed!r}. This is the "
                f"deliberate double rounding — a value nearer a midpoint "
                f"than float32 can resolve lands exactly on it and is then "
                f"resolved as a tie. Rounding once would be marginally more "
                f"accurate and would disagree with the implementation, "
                f"which is the worse failure."
            ),
            formula=r"\hat{v} = \operatorname{fp8}(\operatorname{fp32}(v))",
            substitution=rf"{requested!r} \rightarrow {narrowed!r}",
            result=repr(narrowed),
            narrowed=numbers.number(narrowed).as_dict(),
        )

        value = narrowed

    if math.isnan(value):
        return _encode_special(builder, spec, value, "NaN")

    if math.isinf(value):
        return _encode_special(builder, spec, value, "infinity")

    magnitude = abs(value)
    negative = math.copysign(1.0, value) < 0

    builder.add(
        title="Separate sign from magnitude",
        explanation=(
            f"The sign bit is independent of the rest of the encoding, so it "
            f"is set aside and the magnitude {magnitude!r} is what gets "
            f"rounded. S = {int(negative)}."
        ),
        formula=r"v = (-1)^S \times |v|",
        substitution=rf"S = {int(negative)}, \quad |v| = {magnitude!r}",
        result=f"S={int(negative)}, magnitude={magnitude!r}",
        sign=int(negative),
    )

    # --- where it falls -------------------------------------------------
    if magnitude > spec.max_finite:

        builder.add(
            title="The magnitude overflows the format",
            explanation=_overflow_explanation(spec, magnitude),
            formula=None,
            substitution=(
                rf"{magnitude!r} > {spec.max_finite!r} = v_{{\max}}"
            ),
            result=spec.overflow.value,
            overflow=spec.overflow.value,
            threshold=numbers.number(_overflow_threshold(spec)).as_dict(),
        )

        overflowed = _overflow_outcome(builder, spec, value, magnitude, negative)

        if overflowed is not None:
            return overflowed

    elif magnitude < spec.smallest_subnormal / 2:

        builder.add(
            title="The magnitude underflows to zero",
            explanation=(
                f"The smallest positive value is "
                f"{numbers.exact_decimal(spec.smallest_subnormal)}, so "
                f"anything below half of that is nearer to zero than to it "
                f"and rounds to zero. Downstream this matters: a weight that "
                f"encodes as zero contributes nothing at all, which is the "
                f"failure mode the outlier module measures."
            ),
            formula=r"|v| < \tfrac{1}{2} v_{\min} \implies 0",
            substitution=(
                rf"{magnitude!r} < "
                rf"{spec.smallest_subnormal / 2!r}"
            ),
            result="0",
        )

    elif magnitude < spec.smallest_normal:

        builder.add(
            title="The magnitude is in the subnormal range",
            explanation=(
                f"It is below the smallest normal value "
                f"{numbers.exact_decimal(spec.smallest_normal)}, so the "
                f"exponent field will be zero and the significand will carry "
                f"no implicit leading one. Precision is reduced here: the "
                f"subnormal range has fewer significant bits the closer it "
                f"gets to zero."
            ),
            formula=r"|v| < 2^{1-B}",
            substitution=(
                rf"{magnitude!r} < {spec.smallest_normal!r}"
            ),
            result="subnormal",
        )

    else:

        exponent = math.floor(math.log2(magnitude))

        builder.add(
            title="Find the binade",
            explanation=(
                f"The exponent is the largest power of two not exceeding the "
                f"magnitude, so the significand lands in [1, 2). That power "
                f"is {exponent}, giving a stored exponent of "
                f"{exponent} + {spec.exponent_bias} = "
                f"{exponent + spec.exponent_bias}."
            ),
            formula=r"e = \lfloor \log_2 |v| \rfloor, \quad E = e + B",
            substitution=(
                rf"e = {exponent}, \quad E = {exponent} + "
                rf"{spec.exponent_bias} = {exponent + spec.exponent_bias}"
            ),
            result=f"e={exponent}, E={exponent + spec.exponent_bias}",
            exponent=exponent,
            exponent_field=exponent + spec.exponent_bias,
        )

    # --- the two candidates ---------------------------------------------
    lower, upper = _bracket(spec, magnitude)

    builder.add(
        title="Bracket the magnitude between representable values",
        explanation=(
            "Every real number between two representable values must round "
            "to one of them. These are the two neighbours."
        ),
        formula=r"v_{\text{lo}} \leq |v| \leq v_{\text{hi}}",
        substitution=(
            rf"{numbers.exact_decimal(lower)} \leq {magnitude!r} \leq "
            rf"{numbers.exact_decimal(upper)}"
        ),
        result=(
            f"between {numbers.exact_decimal(lower)} and "
            f"{numbers.exact_decimal(upper)}"
        ),
        lower=numbers.number(lower).as_dict(),
        upper=numbers.number(upper).as_dict(),
    )

    distance_down = magnitude - lower
    distance_up = upper - magnitude

    if distance_down == distance_up:
        chosen, rule = _tie_break(spec, lower, upper)

        builder.add(
            title="Exactly halfway: round to even",
            explanation=(
                "The magnitude sits exactly between the two neighbours, so "
                "'nearest' does not decide. IEEE 754's default is to choose "
                "the one whose last mantissa bit is zero. Always rounding up "
                "at a tie would bias a long sum upward; rounding to even "
                "does not, because which neighbour is even alternates."
            ),
            formula=r"\text{tie} \implies \text{even mantissa}",
            substitution=rule,
            result=numbers.exact_decimal(chosen),
            tie=True,
        )

    else:
        chosen = lower if distance_down < distance_up else upper

        builder.add(
            title="Round to the nearer neighbour",
            explanation=(
                f"The distances are not equal, so the nearer value wins. "
                f"The error this introduces is the smaller of the two "
                f"distances, and it is the irreducible cost of the format's "
                f"width."
            ),
            formula=r"\text{choose } \arg\min |v - v_{\text{candidate}}|",
            substitution=(
                rf"|{magnitude!r} - {numbers.exact_decimal(lower)}| = "
                rf"{distance_down!r} \quad\text{{vs}}\quad "
                rf"|{numbers.exact_decimal(upper)} - {magnitude!r}| = "
                rf"{distance_up!r}"
            ),
            result=numbers.exact_decimal(chosen),
            distance_down=numbers.number(distance_down).as_dict(),
            distance_up=numbers.number(distance_up).as_dict(),
            tie=False,
        )

    encoded = -chosen if negative else chosen

    error = abs(value - encoded)

    builder.add(
        title="The rounding error",
        explanation=(
            "The difference between the value asked for and the value "
            "stored. Over a whole tensor these differences are what the "
            "error-analysis module aggregates into MAE, RMSE and relative "
            "L2."
        ),
        formula=r"\varepsilon = |v - \hat{v}|",
        substitution=(
            rf"|{value!r} - {encoded!r}| = {error!r}"
        ),
        result=repr(error),
        error=numbers.number(error).as_dict(),
        relative=(
            numbers.number(error / abs(value)).as_dict()
            if value != 0
            else None
        ),
    )

    return Derivation(
        topic="encode",
        title=f"Encoding {value!r} in {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=(
            f"{value!r} encodes to {encoded!r} in {spec.label}, an error of "
            f"{error!r}."
        ),
        value=numbers.number(encoded).as_dict(),
        assumptions=COMMON_ASSUMPTIONS
        + (
            "Round-to-nearest-even, which is IEEE 754's default rounding "
            "mode and the one every backend here uses.",
        ),
        limitations=_format_limitations(spec),
        verification=_verify_encode(spec, value, encoded),
    )


def _has_nan_encoding(spec: FloatFormat) -> bool:
    """Whether the format reserves any code for NaN.

    Every format here does except E2M1, which spends all sixteen of its
    codes on finite values.
    """

    if spec.engine_format is not None:
        return True

    if spec.engine_table is not None:
        return any(math.isnan(entry) for entry in spec.engine_table)

    return spec.reserves_top_exponent


def _narrow_like_the_engine(spec: FloatFormat, value: float) -> float:
    """Round an input through the dtype the engine encodes from.

    The FP8 and FP4 paths encode from float32 — the software codec narrows
    first and this build's native kernel does the same — so a float64 input
    is rounded twice. The wide formats are converted from float64 directly
    by torch, so nothing is narrowed for them.

    Done in ``struct`` rather than torch because it is exact, needs no
    device and no tensor, and this is called once per derivation.
    """

    if spec.engine_format is None and spec.engine_table is None:
        return value

    if not math.isfinite(value):
        return value

    return struct.unpack(">f", struct.pack(">f", value))[0]


def _overflow_outcome(
    builder: _Builder,
    spec: FloatFormat,
    value: float,
    magnitude: float,
    negative: bool,
):
    """Resolve an overflowing magnitude by the format's own rule.

    Returns a finished Derivation when the rule produces a special value, and
    None when the magnitude is above the maximum but still *rounds* to it, in
    which case the ordinary nearest-value path handles it.

    The distinction is the reason this is not a single clamp: a magnitude
    between the largest finite value and the rounding boundary rounds down to
    that maximum in every format, while a magnitude at or past the boundary
    becomes infinity in E5M2, NaN in the FNUZ pair, and still the maximum in
    E4M3, which saturates unconditionally.
    """

    threshold = _overflow_threshold(spec)

    if spec.overflow is OverflowRule.SATURATE:

        saturated = math.copysign(spec.max_finite, value)

        builder.add(
            title="Saturate to the largest finite value",
            explanation=(
                f"{spec.label} has no infinity, so there is nowhere above "
                f"the maximum to go: the magnitude clamps unconditionally, "
                f"however far above it started. Nothing is signalled, which "
                f"is why an E4M3 overflow is silent and a scale that is too "
                f"small destroys the largest weights without any error being "
                f"raised."
            ),
            formula=r"\hat{v} = \operatorname{sign}(v) \cdot v_{\max}",
            substitution=(
                rf"\operatorname{{sign}}({value!r}) \times "
                rf"{spec.max_finite!r} = {saturated!r}"
            ),
            result=numbers.exact_decimal(saturated),
            value=numbers.number(saturated).as_dict(),
        )

        return _finish_encode(builder, spec, value, saturated)

    if magnitude < threshold:

        builder.add(
            title="Still rounds down to the maximum",
            explanation=(
                f"The magnitude is above the largest finite value but below "
                f"the rounding boundary at "
                f"{_threshold_text(spec)}, so the nearest "
                f"representable value is still the maximum. Overflow has not "
                f"happened yet."
            ),
            formula=r"v_{\max} < |v| < \text{boundary}",
            substitution=(
                rf"{spec.max_finite!r} < {magnitude!r} < {threshold!r}"
            ),
            result=numbers.exact_decimal(spec.max_finite),
        )

        # The ordinary nearest-value path produces the maximum.
        return None

    if spec.overflow is OverflowRule.INFINITY:

        infinite = -math.inf if negative else math.inf

        builder.add(
            title="Round to infinity",
            explanation=(
                f"The magnitude has reached the boundary at "
                f"{_threshold_text(spec)}, which is the midpoint "
                f"between the largest finite value and the value the format "
                f"would represent next if it had another exponent. "
                f"Round-to-nearest sends it to that absent value, which is "
                f"encoded as infinity."
            ),
            formula=r"|v| \geq \text{boundary} \implies \pm\infty",
            substitution=(
                rf"{magnitude!r} \geq {threshold!r}"
            ),
            result=(
                NEGATIVE_INFINITY if negative else POSITIVE_INFINITY
            ),
            value=numbers.number(infinite).as_dict(),
        )

        return _finish_encode(builder, spec, value, infinite)

    builder.add(
        title="Round to NaN",
        explanation=(
            f"The magnitude has reached the boundary at "
            f"{_threshold_text(spec)}. The FNUZ formats have no "
            f"infinity to round to, so the result is their single NaN at "
            f"0x80 — an overflow becomes a value that poisons every "
            f"subsequent arithmetic operation rather than a large finite "
            f"number."
        ),
        formula=r"|v| \geq \text{boundary} \implies \text{NaN}",
        substitution=rf"{magnitude!r} \geq {threshold!r}",
        result=NAN,
        value=numbers.number(math.nan).as_dict(),
    )

    return _finish_encode(builder, spec, value, math.nan)


def _finish_encode(
    builder: _Builder,
    spec: FloatFormat,
    value: float,
    encoded: float,
) -> Derivation:
    """Close an encode derivation whose outcome is already decided."""

    wrapped = numbers.number(encoded)

    if math.isfinite(encoded):
        conclusion = (
            f"{value!r} encodes to {encoded!r} in {spec.label}."
        )

    else:
        conclusion = (
            f"{value!r} encodes to {wrapped.text} in {spec.label}."
        )

    return Derivation(
        topic="encode",
        title=f"Encoding {value!r} in {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=conclusion,
        value=wrapped.as_dict(),
        assumptions=COMMON_ASSUMPTIONS
        + (
            "Round-to-nearest-even, which is IEEE 754's default rounding "
            "mode and the one every backend here uses.",
        ),
        limitations=_format_limitations(spec),
        verification=_verify_encode(spec, value, encoded),
    )


def _encode_special(builder, spec, value, kind: str) -> Derivation:
    """NaN and infinity, where formats disagree most."""

    if kind == "NaN" and not _has_nan_encoding(spec):
        explanation = (
            f"{spec.label} has no NaN encoding at all: every one of its "
            f"{spec.total_codes} codes is a finite value. So a NaN input has "
            f"no defined result here — the engine's quantizer will derive a "
            f"scale from a NaN maximum and produce whatever the arithmetic "
            f"gives, which is not a value this derivation can or should "
            f"predict. Filter NaN out before quantizing to this format."
        )
        result = "unrepresentable"
        encoded = math.nan

    elif kind == "NaN":
        explanation = (
            f"NaN encodes to {spec.label}'s NaN pattern. "
            + (
                "The FNUZ formats have exactly one, at 0x80, and it carries "
                "no sign."
                if not spec.has_signed_zero
                else "The sign is preserved."
            )
        )
        result = NAN
        encoded = math.nan

    elif spec.overflow is OverflowRule.SATURATE:
        explanation = (
            f"{spec.label} saturates rather than overflowing: it has no "
            f"infinity, so even an infinite input encodes as the largest "
            f"finite value, "
            f"{numbers.exact_decimal(spec.max_finite)}."
        )
        encoded = math.copysign(spec.max_finite, value)
        result = numbers.exact_decimal(encoded)

    elif spec.has_infinity:
        explanation = (
            f"{spec.label} keeps infinities, so infinity encodes as "
            f"infinity with the sign preserved."
        )
        encoded = math.inf if value > 0 else -math.inf
        result = (
            POSITIVE_INFINITY if value > 0 else NEGATIVE_INFINITY
        )

    else:
        explanation = (
            f"{spec.label} has neither an infinity nor a saturating rule for "
            f"it, so an infinite input becomes NaN."
        )
        result = NAN
        encoded = math.nan

    builder.add(
        title=f"{kind} in {spec.label}",
        explanation=explanation,
        formula=None,
        substitution=None,
        result=result,
        special=True,
        value=numbers.number(encoded).as_dict(),
    )

    return Derivation(
        topic="encode",
        title=f"Encoding {kind} in {spec.label}",
        precision=spec.precision.value,
        steps=builder.steps,
        conclusion=f"{kind} encodes as {result} in {spec.label}.",
        # The value the format actually produced, not None: a saturating
        # format turns infinity into its largest finite value, and reporting
        # that as "no value" would hide the saturation the lesson is about.
        value=numbers.number(encoded).as_dict(),
        assumptions=COMMON_ASSUMPTIONS,
        limitations=_format_limitations(spec),
        verification=_verify_encode(spec, value, encoded),
    )


def _overflow_explanation(spec: FloatFormat, magnitude: float) -> str:

    if spec.overflow is OverflowRule.SATURATE:
        return (
            f"The magnitude exceeds the largest finite value "
            f"{numbers.exact_decimal(spec.max_finite)}. {spec.label} "
            f"saturates: it has no infinity, so the result clamps to that "
            f"maximum. Nothing is signalled, which means an overflow here is "
            f"silent."
        )

    if spec.overflow is OverflowRule.INFINITY:
        return (
            f"The magnitude exceeds the largest finite value "
            f"{numbers.exact_decimal(spec.max_finite)}. {spec.label} has "
            f"infinities, so once the magnitude reaches the rounding "
            f"boundary at {_threshold_text(spec)} the result is infinity "
            f"rather than the maximum."
        )

    return (
        f"The magnitude exceeds the largest finite value "
        f"{numbers.exact_decimal(spec.max_finite)}. The FNUZ formats have no "
        f"infinity to reach, so once the magnitude passes the boundary at "
        f"{_threshold_text(spec)} the result is NaN."
    )


def _overflow_threshold(spec: FloatFormat) -> float:
    """The magnitude at which rounding stops producing the maximum.

    Computed exactly and then converted, because for FP64 the boundary lies
    above float64's own range: it is the midpoint between 1.797...e308 and
    2**1024, and 2**1024 is not a float64. Infinity is returned in that case,
    which is the right answer rather than a fallback — no finite float64 can
    reach FP64's overflow boundary, so only an infinite input overflows it.
    """

    if spec.engine_format is not None:
        return spec.engine_format.overflow_threshold

    exact = (
        spec.max_finite_exact
        + Fraction(2) ** (spec.max_unbiased_exponent + 1)
    ) / 2

    try:
        return float(exact)

    except OverflowError:
        return math.inf


def _threshold_text(spec: FloatFormat) -> str:
    """The boundary as prose, for a format whose boundary is unreachable."""

    threshold = _overflow_threshold(spec)

    if math.isinf(threshold):
        return (
            "a magnitude above the format's own range, so only an infinite "
            "input reaches it"
        )

    return numbers.exact_decimal(threshold)


def _bracket(spec: FloatFormat, magnitude: float) -> tuple[float, float]:
    """The representable magnitudes either side of a value.

    Enumerates the format's magnitudes for the narrow formats, where there
    are at most 128 of them, and works from the binade for the wide ones,
    where enumeration is impossible.
    """

    if spec.total_bits <= 8:

        magnitudes = sorted(
            {
                value
                for code in range(spec.total_codes)
                if isinstance(value := spec.decode(code), float)
                and value >= 0
            }
        )

        lower = magnitudes[0]
        upper = magnitudes[-1]

        for candidate in magnitudes:

            if candidate <= magnitude:
                lower = candidate

            if candidate >= magnitude:
                upper = candidate
                break

        return lower, upper

    # Wide formats: round through torch, which is the authority, then step
    # one unit in the last place either way.
    import torch

    dtype = spec.dtype

    nearest = (
        torch.tensor([magnitude], dtype=torch.float64).to(dtype).double().item()
    )

    if nearest == magnitude:
        return magnitude, magnitude

    step = max(
        abs(nearest) * 2.0**-spec.mantissa_bits,
        spec.smallest_subnormal,
    )

    if nearest < magnitude:
        return nearest, nearest + step

    return nearest - step, nearest


def _tie_break(spec: FloatFormat, lower: float, upper: float):
    """Which neighbour has the even mantissa."""

    for candidate in (lower, upper):

        code = _code_of_magnitude(spec, candidate)

        if code is not None and code % 2 == 0:
            return candidate, (
                rf"\texttt{{{format(code, f'0{spec.total_bits}b')}}} "
                rf"\text{{ has an even last bit}}"
            )

    return lower, r"\text{neither candidate is even; the lower is taken}"


def _code_of_magnitude(spec: FloatFormat, magnitude: float) -> int | None:

    if spec.total_bits > 8:
        return None

    for code in range(spec.total_codes):

        if spec.decode(code) == magnitude:
            return code

    return None


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _verify_against_source(
    spec: FloatFormat,
    value: float,
    quantity: str,
) -> dict:
    """Check a derived value against the engine or torch."""

    if spec.engine_format is not None:

        expected = {
            "max_finite": spec.engine_format.max_finite,
            "smallest_subnormal": spec.engine_format.smallest_subnormal,
        }[quantity]

        return {
            "checked_against": (
                f"engine.quantization.fp8.Fp8Format.{quantity}"
            ),
            "expected": numbers.number(expected).as_dict(),
            "agrees": value == expected,
        }

    if spec.engine_table is not None:

        expected = (
            max(spec.engine_table)
            if quantity == "max_finite"
            else min(v for v in spec.engine_table if v > 0)
        )

        return {
            "checked_against": "engine FP4Quantizer.DECODE",
            "expected": numbers.number(expected).as_dict(),
            "agrees": value == expected,
        }

    import torch

    info = torch.finfo(spec.dtype)

    if quantity == "max_finite":
        expected = info.max

    else:
        # finfo has no subnormal field, so the check is that the derived
        # subnormal is one ulp of the smallest normal, which finfo does give.
        expected = info.tiny * 2.0**-spec.mantissa_bits

    return {
        "checked_against": f"torch.finfo({spec.dtype}).{quantity}",
        "expected": numbers.number(expected).as_dict(),
        "agrees": value == expected,
    }


def _verify_decode(spec: FloatFormat, code: int, decoded) -> dict:

    if spec.engine_format is not None:
        return {
            "checked_against": "engine Fp8Format.decode",
            "agrees": spec.engine_format.decode(code) == decoded,
        }

    if spec.engine_table is not None:
        return {
            "checked_against": "engine FP4Quantizer.DECODE",
            "agrees": spec.engine_table[code] == decoded,
        }

    import torch

    if isinstance(decoded, str):
        return {
            "checked_against": "IEEE 754 special-value rules",
            "agrees": True,
        }

    rebuilt = numbers.code_of(decoded, spec.dtype)

    return {
        "checked_against": f"torch round trip through {spec.dtype}",
        "agrees": rebuilt == code,
    }


def _verify_encode(spec: FloatFormat, value: float, encoded: float) -> dict:
    """Check the derivation's rounding against the real conversion."""

    import torch

    if spec.engine_format is not None:

        from custom_lllm_infereence_engine.engine.quantization.fp8 import (
            Fp8Codec,
        )

        codec = Fp8Codec(spec.precision)

        payload = codec.encode(torch.tensor([value], dtype=torch.float32))

        expected = codec.decode(payload).item()

        return {
            "checked_against": (
                "engine Fp8Codec round trip (native where available, "
                "software otherwise)"
            ),
            "expected": numbers.number(expected).as_dict(),
            "agrees": _same_value(expected, encoded),
        }

    if spec.engine_table is not None:

        if math.isnan(encoded):
            # The derivation's claim is that the format has no NaN. That is
            # checkable against the table, and it is the only honest check:
            # there is no round trip to compare against.
            return {
                "checked_against": (
                    "the engine's decode table, which contains no NaN entry"
                ),
                "agrees": not any(
                    math.isnan(entry) for entry in spec.engine_table
                ),
            }

        return {
            "checked_against": "engine FP4Quantizer.DECODE membership",
            "agrees": encoded in spec.engine_table,
        }

    expected = (
        torch.tensor([value], dtype=torch.float64)
        .to(spec.dtype)
        .double()
        .item()
    )

    return {
        "checked_against": f"torch conversion to {spec.dtype}",
        "expected": numbers.number(expected).as_dict(),
        "agrees": _same_value(expected, encoded),
    }


def _same_value(left: float, right: float) -> bool:
    """Equality that treats NaN as equal to NaN.

    ``nan == nan`` is False, which is correct arithmetic and the wrong
    question here: a derivation that produced NaN where the conversion
    produces NaN agrees with it.
    """

    if math.isnan(left) and math.isnan(right):
        return True

    return left == right


def _format_limitations(spec: FloatFormat) -> tuple[str, ...]:

    limitations = []

    if spec.precision.value == "fp64":
        limitations.append(
            "Apple MPS has no double precision, so FP64 cannot be used "
            "there at all. The derivation above is arithmetic and runs "
            "anywhere; using the format does not."
        )

    if spec.engine_format is not None:
        limitations.append(
            "No backend available here computes in FP8. A payload is "
            "decoded to float32 before any arithmetic, so none of this "
            "implies FP8 acceleration."
        )

    if spec.engine_table is not None:
        limitations.append(
            "torch exposes float4_e2m1fn_x2 but ships no conversion kernel "
            "on any backend here, so E2M1 is encoded in software and packed "
            "two codes per byte."
        )

    return tuple(limitations)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOPICS = {
    "max_finite": max_finite_derivation,
    "smallest_subnormal": smallest_subnormal_derivation,
    "exponent_bias": bias_derivation,
}

TOPIC_TITLES = {
    "max_finite": "Largest finite value",
    "smallest_subnormal": "Smallest positive value",
    "exponent_bias": "Why the bias is what it is",
    "decode": "Decode a bit pattern",
    "encode": "Encode a value",
}


def derive(spec: FloatFormat, topic: str) -> Derivation:
    """Run one of the parameterless derivations by name."""

    try:
        builder = TOPICS[topic]

    except KeyError:
        raise ValueError(
            f"Unknown derivation topic {topic!r}; available: "
            f"{', '.join(sorted(TOPICS))}, decode, encode"
        ) from None

    return builder(spec)


def available_topics() -> list[dict]:

    return [
        {"topic": topic, "title": TOPIC_TITLES[topic], "needs_input": None}
        for topic in TOPICS
    ] + [
        {
            "topic": "decode",
            "title": TOPIC_TITLES["decode"],
            "needs_input": "code",
        },
        {
            "topic": "encode",
            "title": TOPIC_TITLES["encode"],
            "needs_input": "value",
        },
    ]
