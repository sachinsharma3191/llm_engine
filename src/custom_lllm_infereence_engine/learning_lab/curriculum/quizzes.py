r"""The practice engine: deterministic questions with diagnosed answers.

No external AI and no language model. Questions are *generated* from the
engine's own format specifications, so a question about E4M3's maximum
exponent field is correct because the engine says so, and the expected answer
cannot drift from the implementation.

Diagnosing a wrong answer
-------------------------
The useful feedback is not "incorrect, the answer is 254". It is "you used
the bias where the stored exponent belongs" — and that can be said
deterministically, because the characteristic mistakes produce *specific*
wrong numbers. For a question about the largest finite stored exponent:

* answering 256 means the exponent fields were counted from one
* answering 255 means the reserved all-ones field was not subtracted
* answering 127 means the bias was given instead
* answering 128 means the bias was computed as 2^(e-1) rather than 2^(e-1)-1

Each of those is a predicate on the submitted value, evaluated in order, and
each carries an explanation of the specific confusion. When no predicate
matches, the engine says so and walks the derivation instead of inventing a
reason — a guess about someone's reasoning is worse than an honest "here is
how it is done".

Statelessness
-------------
A question's identifier encodes the template and its parameters, so a
submitted answer is checked by regenerating the question rather than by
looking it up. Nothing has to be stored between generating and answering,
which also means a bookmarked question is still answerable tomorrow.
"""

import math
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.learning_lab.adapters import numbers
from custom_lllm_infereence_engine.learning_lab.adapters.formats import (
    FLOAT_FORMAT_ORDER,
    FloatFormat,
    float_format,
)
from custom_lllm_infereence_engine.learning_lab.adapters.integer import (
    INTEGER_PRECISIONS,
    integer_format,
)

# Separator in a question id. Chosen because no precision value or template
# key contains it.
SEPARATOR = "|"


class AnswerKind(str, Enum):
    """What sort of answer a question takes, which decides the input widget."""

    MULTIPLE_CHOICE = "multiple_choice"
    INTEGER = "integer"
    NUMERIC = "numeric"
    BINARY = "binary"
    FORMULA = "formula"


@dataclass(frozen=True)
class Misconception:
    """One characteristic wrong answer and what it reveals."""

    # The value that indicates this confusion.
    answer: object

    # What the learner did, in the second person.
    diagnosis: str

    # Optional label for grouping in the revision dashboard.
    tag: str = "general"

    def matches(self, submitted, tolerance: float) -> bool:

        if isinstance(self.answer, str):
            return str(submitted).strip().lower() == self.answer.lower()

        try:
            return _close(float(submitted), float(self.answer), tolerance)

        except (TypeError, ValueError):
            return False


@dataclass(frozen=True)
class Question:
    """One practice question, fully specified."""

    question_id: str
    template: str

    module: str
    lesson: str

    kind: AnswerKind
    prompt: str

    # The correct answer. A number, an int, or a string for formula/binary.
    answer: object

    # Context shown with the question: the format's fields, a tensor, etc.
    context: dict = field(default_factory=dict)

    # For multiple choice, in presentation order.
    choices: tuple[str, ...] = field(default_factory=tuple)

    # Relative tolerance for a numeric answer. Exact for integers.
    tolerance: float = 1e-9

    # Progressive hints, shown on request.
    hints: tuple[str, ...] = field(default_factory=tuple)

    # Characteristic wrong answers.
    misconceptions: tuple[Misconception, ...] = field(default_factory=tuple)

    # The worked explanation, shown after answering either way.
    explanation: str = ""

    # A derivation topic the frontend can link to for the full walk-through.
    derivation: dict | None = None

    difficulty: str = "core"

    def as_dict(self, include_answer: bool = False) -> dict:
        """The question. The answer is withheld unless explicitly asked for."""

        described = {
            "question_id": self.question_id,
            "template": self.template,
            "module": self.module,
            "lesson": self.lesson,
            "kind": self.kind.value,
            "prompt": self.prompt,
            "context": self.context,
            "choices": list(self.choices),
            "hints": list(self.hints),
            "difficulty": self.difficulty,
        }

        if include_answer:
            described["answer"] = self.answer
            described["explanation"] = self.explanation

        return described


@dataclass(frozen=True)
class Verdict:
    """The result of checking one answer."""

    question_id: str
    submitted: object

    correct: bool

    # The diagnosis when a misconception matched, else None.
    diagnosis: str | None
    diagnosis_tag: str | None

    # Always present: how the answer is actually arrived at.
    explanation: str

    expected: object

    # True when the answer was wrong and no known pattern explained it.
    unexplained: bool = False

    def as_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "submitted": self.submitted,
            "correct": self.correct,
            "diagnosis": self.diagnosis,
            "diagnosis_tag": self.diagnosis_tag,
            "unexplained": self.unexplained,
            "explanation": self.explanation,
            "expected": self.expected,
        }


def _close(left: float, right: float, tolerance: float) -> bool:

    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)

    if math.isinf(left) or math.isinf(right):
        return left == right

    return math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)


# ---------------------------------------------------------------------------
# Floating-point templates
# ---------------------------------------------------------------------------

def _max_exponent_field(precision: str) -> Question:

    spec = float_format(precision)

    ieee_bias = (1 << (spec.exponent_bits - 1)) - 1

    return Question(
        question_id=f"max_exponent_field{SEPARATOR}{precision}",
        template="max_exponent_field",
        module="floating-point",
        lesson="largest-finite-value",
        kind=AnswerKind.INTEGER,
        prompt=(
            f"{spec.label} has {spec.exponent_bits} exponent bits. Read as "
            f"an unsigned integer, what is the largest value the exponent "
            f"field can hold?"
        ),
        answer=spec.max_exponent_field,
        context={
            "precision": precision,
            "exponent_bits": spec.exponent_bits,
            "exponent_bias": spec.exponent_bias,
        },
        hints=(
            f"{spec.exponent_bits} bits give "
            f"2^{spec.exponent_bits} distinct patterns.",
            "The patterns are numbered from zero, not from one.",
        ),
        misconceptions=(
            Misconception(
                answer=spec.exponent_combinations,
                diagnosis=(
                    f"You gave the number of *patterns* rather than the "
                    f"largest *value*. {spec.exponent_bits} bits give "
                    f"{spec.exponent_combinations} patterns, but they are "
                    f"numbered 0 to {spec.max_exponent_field} — counting "
                    f"starts at zero, so the largest is one less than the "
                    f"count. This off-by-one puts every value that depends "
                    f"on it a factor of two out."
                ),
                tag="off_by_one",
            ),
            Misconception(
                answer=spec.max_finite_exponent_field,
                diagnosis=(
                    f"You gave {spec.max_finite_exponent_field}, the largest "
                    f"exponent field that denotes a *finite* value. The "
                    f"question asked what the field can hold, which includes "
                    f"the pattern reserved for the specials. Both numbers "
                    f"matter and they are one apart."
                ),
                tag="finite_vs_field",
            ),
            Misconception(
                answer=spec.exponent_bias,
                diagnosis=(
                    f"You gave the bias, {spec.exponent_bias}. The bias is "
                    f"subtracted from the stored exponent to get the actual "
                    f"one; it is not the field's range. Confusing the two is "
                    f"the most common mistake here."
                ),
                tag="bias_confusion",
            ),
            Misconception(
                answer=ieee_bias + 1,
                diagnosis=(
                    f"You gave {ieee_bias + 1}, which is "
                    f"2^({spec.exponent_bits} - 1) — the bias formula "
                    f"without its '- 1'. The bias is "
                    f"2^(exponent bits - 1) - 1 = {ieee_bias}, and the "
                    f"field's maximum is a different quantity again."
                ),
                tag="bias_formula",
            ),
        ),
        explanation=(
            f"{spec.exponent_bits} bits give "
            f"2^{spec.exponent_bits} = {spec.exponent_combinations} "
            f"patterns. Numbered from zero, the largest is "
            f"{spec.exponent_combinations} - 1 = {spec.max_exponent_field}."
        ),
        derivation={"precision": precision, "topic": "max_finite"},
    )


def _stored_exponent(precision: str, actual: int) -> Question:
    """The brief's bias-versus-stored-exponent confusion, directly."""

    spec = float_format(precision)

    if not spec.min_normal_exponent <= actual <= spec.max_unbiased_exponent:
        raise ValueError(
            f"2^{actual} is outside {spec.label}'s normal exponent range "
            f"[{spec.min_normal_exponent}, {spec.max_unbiased_exponent}]"
        )

    stored = actual + spec.exponent_bias

    return Question(
        question_id=f"stored_exponent{SEPARATOR}{precision}{SEPARATOR}{actual}",
        template="stored_exponent",
        module="floating-point",
        lesson="bias-derivation",
        kind=AnswerKind.INTEGER,
        prompt=(
            f"In {spec.label}, a normal value whose actual exponent is "
            f"2^{actual} has what stored exponent field E?"
        ),
        answer=stored,
        context={
            "precision": precision,
            "actual_exponent": actual,
            "exponent_bias": spec.exponent_bias,
        },
        hints=(
            "The stored field is biased: e = E - B.",
            f"Rearranged, E = e + B, and B = {spec.exponent_bias}.",
        ),
        misconceptions=(
            Misconception(
                answer=actual - spec.exponent_bias,
                diagnosis=(
                    f"You subtracted the bias instead of adding it. "
                    f"Decoding goes e = E - B, so encoding goes the other "
                    f"way: E = e + B = {actual} + {spec.exponent_bias} = "
                    f"{stored}. Getting the direction wrong is easy because "
                    f"the decoding formula is the one usually written down."
                ),
                tag="bias_direction",
            ),
            Misconception(
                answer=spec.exponent_bias,
                diagnosis=(
                    f"You gave the bias itself, {spec.exponent_bias}. That "
                    f"is the stored exponent of 2^0, not of 2^{actual}. The "
                    f"bias is the offset, not the answer."
                ),
                tag="bias_confusion",
            ),
            Misconception(
                answer=actual,
                diagnosis=(
                    f"You gave the actual exponent, {actual}, unchanged. "
                    f"The field stores it *biased*, which is the whole "
                    f"reason a negative exponent can be held in an unsigned "
                    f"field."
                ),
                tag="bias_omitted",
            ),
        ),
        explanation=(
            f"E = e + B = {actual} + {spec.exponent_bias} = {stored}."
        ),
        derivation={"precision": precision, "topic": "exponent_bias"},
    )


def _significand_value(precision: str) -> Question:
    """The brief's 1.5 x 2^1 example, generalized."""

    spec = float_format(precision)

    exponent = 1

    significand = Fraction(3, 2) if spec.mantissa_bits >= 1 else Fraction(1)

    value = float(significand) * 2.0**exponent

    return Question(
        question_id=f"significand_value{SEPARATOR}{precision}",
        template="significand_value",
        module="floating-point",
        lesson="encode-and-decode",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"A {spec.label} value has significand "
            f"{numbers.exact_decimal(float(significand))} and actual "
            f"exponent 2^{exponent}. What is the value?"
        ),
        answer=value,
        context={
            "precision": precision,
            "significand": str(significand),
            "exponent": exponent,
        },
        hints=(
            "The value is the significand multiplied by the power of two.",
            f"{numbers.exact_decimal(float(significand))} x "
            f"2^{exponent} = ?",
        ),
        misconceptions=(
            Misconception(
                answer=2.0**exponent,
                diagnosis=(
                    f"You gave 2^{exponent} = {2.0**exponent}, dropping the "
                    f"significand. The exponent alone is only the *binade* "
                    f"the value sits in; the significand says where in that "
                    f"binade. Multiplying by "
                    f"{numbers.exact_decimal(float(significand))} gives "
                    f"{numbers.exact_decimal(value)}."
                ),
                tag="significand_omitted",
            ),
            Misconception(
                answer=float(significand),
                diagnosis=(
                    f"You gave the significand alone, dropping the factor of "
                    f"2^{exponent}. Both terms are needed: "
                    f"{numbers.exact_decimal(float(significand))} x "
                    f"2^{exponent} = {numbers.exact_decimal(value)}."
                ),
                tag="exponent_omitted",
            ),
            Misconception(
                answer=float(significand) + 2.0**exponent,
                diagnosis=(
                    "You added the significand and the power of two. The "
                    "formula multiplies them: the exponent scales the "
                    "significand rather than offsetting it."
                ),
                tag="added_instead_of_multiplied",
            ),
            Misconception(
                answer=float(significand - 1) * 2.0**exponent,
                diagnosis=(
                    "You dropped the implicit leading one, using the "
                    "fraction where the significand belongs. A normal "
                    "value's significand is 1 + F; only a subnormal uses F "
                    "alone."
                ),
                tag="implicit_one_omitted",
            ),
        ),
        explanation=(
            f"v = significand x 2^e = "
            f"{numbers.exact_decimal(float(significand))} x 2^{exponent} = "
            f"{numbers.exact_decimal(value)}."
        ),
    )


def _max_finite_question(precision: str) -> Question:

    spec = float_format(precision)

    without_reservation = (
        float(spec.max_significand) * 2.0 ** (spec.max_exponent_field - spec.exponent_bias)
        if spec.max_exponent_field - spec.exponent_bias < 1024
        else math.inf
    )

    misconceptions = [
        Misconception(
            answer=2.0 ** (spec.max_unbiased_exponent + 1)
            if spec.max_unbiased_exponent < 1023
            else math.inf,
            diagnosis=(
                f"You gave 2^{spec.max_unbiased_exponent + 1}, the top of "
                f"the binade. The largest finite value is just *below* that: "
                f"the significand can approach 2 but never reach it, so the "
                f"maximum is {numbers.exact_decimal(float(spec.max_significand))} "
                f"x 2^{spec.max_unbiased_exponent}."
            ),
            tag="binade_top",
        ),
        Misconception(
            answer=2.0**spec.max_unbiased_exponent,
            diagnosis=(
                f"You gave 2^{spec.max_unbiased_exponent}, which is the "
                f"*bottom* of the top binade — the significand was left at "
                f"1 instead of its maximum "
                f"{numbers.exact_decimal(float(spec.max_significand))}."
            ),
            tag="significand_omitted",
        ),
    ]

    if spec.reserves_top_exponent and math.isfinite(without_reservation):
        misconceptions.append(
            Misconception(
                answer=without_reservation,
                diagnosis=(
                    f"You used the all-ones exponent field "
                    f"({spec.max_exponent_field}) as if it carried a finite "
                    f"value. {spec.label} reserves it for infinity and NaN, "
                    f"so the largest finite exponent field is "
                    f"{spec.max_finite_exponent_field} and the format loses "
                    f"a whole binade of range."
                ),
                tag="reserved_exponent",
            )
        )

    return Question(
        question_id=f"max_finite{SEPARATOR}{precision}",
        template="max_finite",
        module="floating-point",
        lesson="largest-finite-value",
        kind=AnswerKind.NUMERIC,
        prompt=f"What is the largest finite value {spec.label} represents?",
        answer=spec.max_finite,
        context={
            "precision": precision,
            "exponent_bits": spec.exponent_bits,
            "mantissa_bits": spec.mantissa_bits,
            "exponent_bias": spec.exponent_bias,
        },
        tolerance=1e-12,
        hints=(
            "Start from the largest exponent field that is still finite.",
            f"The maximum significand is "
            f"{numbers.exact_decimal(float(spec.max_significand))}.",
            f"v = {numbers.exact_decimal(float(spec.max_significand))} x "
            f"2^{spec.max_unbiased_exponent}.",
        ),
        misconceptions=tuple(misconceptions),
        explanation=(
            f"v = {spec.max_significand} x "
            f"2^{spec.max_unbiased_exponent} = "
            f"{numbers.exact_decimal(spec.max_finite)}."
        ),
        derivation={"precision": precision, "topic": "max_finite"},
        difficulty="core",
    )


def _decode_bits(precision: str, code: int) -> Question:

    spec = float_format(precision)

    pattern = numbers.bit_pattern(
        code, spec.total_bits, spec.exponent_bits, spec.mantissa_bits
    )

    decoded = spec.decode(code)

    exponent_field = (code >> spec.mantissa_bits) & spec.max_exponent_field
    mantissa_field = code & spec.max_mantissa_field

    is_normal = exponent_field != 0

    fraction = Fraction(mantissa_field, spec.mantissa_divisor)

    misconceptions = []

    if isinstance(decoded, float) and is_normal:

        misconceptions.append(
            Misconception(
                answer=float(fraction) * 2.0 ** (
                    exponent_field - spec.exponent_bias
                ),
                diagnosis=(
                    "You left out the implicit leading one. The exponent "
                    "field is non-zero, so this is a normal value and its "
                    "significand is 1 + F, not F. Only exponent field zero "
                    "drops the leading one."
                ),
                tag="implicit_one_omitted",
            )
        )

        misconceptions.append(
            Misconception(
                answer=float(1 + fraction) * 2.0**exponent_field
                if exponent_field < 1024
                else math.inf,
                diagnosis=(
                    f"You used the stored exponent {exponent_field} directly "
                    f"instead of subtracting the bias. The actual exponent "
                    f"is {exponent_field} - {spec.exponent_bias} = "
                    f"{exponent_field - spec.exponent_bias}."
                ),
                tag="bias_omitted",
            )
        )

    return Question(
        question_id=f"decode_bits{SEPARATOR}{precision}{SEPARATOR}{code}",
        template="decode_bits",
        module="floating-point",
        lesson="encode-and-decode",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"The {spec.label} bit pattern {pattern.grouped} "
            f"({pattern.hexadecimal}) decodes to what value?"
        ),
        answer=(
            decoded if isinstance(decoded, float) else str(decoded)
        ),
        context={
            "precision": precision,
            "bits": pattern.grouped,
            "hexadecimal": pattern.hexadecimal,
            "sign_bits": pattern.sign_bits,
            "exponent_bits": pattern.exponent_bits,
            "mantissa_bits": pattern.mantissa_bits,
            "exponent_bias": spec.exponent_bias,
        },
        tolerance=1e-12,
        hints=(
            "Split the pattern into sign, exponent and mantissa fields.",
            f"The bias is {spec.exponent_bias}; subtract it from the "
            f"exponent field.",
            "A non-zero exponent field means a normal value, so the "
            "significand is 1 + F.",
        ),
        misconceptions=tuple(misconceptions),
        explanation=(
            f"S={pattern.sign_bits}, E={exponent_field}, "
            f"M={mantissa_field}. "
            + (
                f"Normal, so v = (1 + {fraction}) x "
                f"2^({exponent_field} - {spec.exponent_bias}) = "
                f"{numbers.number(decoded).text}."
                if isinstance(decoded, float) and is_normal
                else f"This pattern decodes to {numbers.number(decoded).text if isinstance(decoded, float) else decoded}."
            )
        ),
        derivation={
            "precision": precision,
            "topic": "decode",
            "code": code,
        },
        difficulty="stretch",
    )


def _encode_to_bits(precision: str, code: int) -> Question:
    """Binary input: give the bit pattern for a value."""

    spec = float_format(precision)

    pattern = numbers.bit_pattern(
        code, spec.total_bits, spec.exponent_bits, spec.mantissa_bits
    )

    decoded = spec.decode(code)

    return Question(
        question_id=f"encode_to_bits{SEPARATOR}{precision}{SEPARATOR}{code}",
        template="encode_to_bits",
        module="floating-point",
        lesson="encode-and-decode",
        kind=AnswerKind.BINARY,
        prompt=(
            f"Write the {spec.total_bits}-bit {spec.label} encoding of "
            f"{numbers.number(decoded).text}. Spaces between fields are "
            f"optional."
        ),
        answer=pattern.bits,
        context={
            "precision": precision,
            "value": numbers.number(decoded).as_dict(),
            "total_bits": spec.total_bits,
            "exponent_bits": spec.exponent_bits,
            "mantissa_bits": spec.mantissa_bits,
            "exponent_bias": spec.exponent_bias,
        },
        hints=(
            "Decide the sign bit first, then the binade.",
            f"E = e + {spec.exponent_bias}.",
            "The mantissa field holds the fraction above the implicit one.",
        ),
        misconceptions=(
            Misconception(
                answer=pattern.bits[1:] + "0",
                diagnosis=(
                    "Your bits are shifted by one place, which usually means "
                    "the sign bit was omitted and the exponent started at "
                    "the first position."
                ),
                tag="field_alignment",
            ),
        ),
        explanation=(
            f"{numbers.number(decoded).text} encodes as "
            f"{pattern.grouped} = {pattern.hexadecimal}."
        ),
        derivation={
            "precision": precision,
            "topic": "decode",
            "code": code,
        },
        difficulty="stretch",
    )


def _bias_formula(precision: str) -> Question:

    spec = float_format(precision)

    return Question(
        question_id=f"bias_formula{SEPARATOR}{precision}",
        template="bias_formula",
        module="floating-point",
        lesson="bias-derivation",
        kind=AnswerKind.FORMULA,
        prompt=(
            "Complete the IEEE rule for the exponent bias, in terms of the "
            "number of exponent bits n. Write it as an expression, for "
            "example '2**(n-1) - 1'."
        ),
        answer="2**(n-1)-1",
        context={
            "precision": precision,
            "exponent_bits": spec.exponent_bits,
            "bias": spec.exponent_bias,
            "accepted_forms": [
                "2**(n-1)-1",
                "2^(n-1)-1",
                "2^(n-1) - 1",
            ],
        },
        hints=(
            "The bias sits just below the midpoint of the field's range.",
            "Half of 2**n is 2**(n-1).",
        ),
        misconceptions=(
            Misconception(
                answer="2**(n-1)",
                diagnosis=(
                    f"You left out the '- 1'. Half of 2^n is 2^(n-1), but "
                    f"the bias is one below that, so for "
                    f"{spec.exponent_bits} bits it is "
                    f"{(1 << (spec.exponent_bits - 1)) - 1} rather than "
                    f"{1 << (spec.exponent_bits - 1)}."
                ),
                tag="bias_formula",
            ),
            Misconception(
                answer="2**n-1",
                diagnosis=(
                    "That is the largest value the exponent *field* can "
                    "hold, not the bias. The bias is roughly half of it."
                ),
                tag="bias_confusion",
            ),
            Misconception(
                answer="2**(n/2)",
                diagnosis=(
                    "Halving the exponent rather than the range. The bias "
                    "halves the *range*, which means subtracting one from "
                    "the exponent: 2^(n-1), not 2^(n/2)."
                ),
                tag="bias_formula",
            ),
        ),
        explanation=(
            f"B = 2^(n-1) - 1. For {spec.label}, n = "
            f"{spec.exponent_bits}, so B = "
            f"{(1 << (spec.exponent_bits - 1)) - 1}"
            + (
                f". {spec.label} then adds one, because the FNUZ variants "
                f"shift the range down: its actual bias is "
                f"{spec.exponent_bias}."
                if spec.exponent_bias != (1 << (spec.exponent_bits - 1)) - 1
                else f", which is its bias."
            )
        ),
    )


def _format_comparison(left: str, right: str) -> Question:

    first = float_format(left)
    second = float_format(right)

    larger = first if first.max_finite > second.max_finite else second
    smaller = second if larger is first else first

    return Question(
        question_id=f"format_comparison{SEPARATOR}{left}{SEPARATOR}{right}",
        template="format_comparison",
        module="floating-point",
        lesson="format-comparison",
        kind=AnswerKind.MULTIPLE_CHOICE,
        prompt=(
            f"{first.label} and {second.label} are both "
            f"{first.total_bits} bits. Which represents the larger finite "
            f"value, and why?"
        )
        if first.total_bits == second.total_bits
        else (
            f"Which of {first.label} and {second.label} represents the "
            f"larger finite value?"
        ),
        answer=larger.precision.value,
        choices=(first.precision.value, second.precision.value),
        context={
            "left": first.as_dict(),
            "right": second.as_dict(),
        },
        hints=(
            "Range is set by the exponent width and the bias, not by the "
            "total width.",
        ),
        misconceptions=(
            Misconception(
                answer=smaller.precision.value,
                diagnosis=(
                    f"{larger.label} reaches "
                    f"{numbers.exact_decimal(larger.max_finite)} against "
                    f"{smaller.label}'s "
                    f"{numbers.exact_decimal(smaller.max_finite)}. "
                    + (
                        f"It has {larger.exponent_bits} exponent bits "
                        f"against {smaller.exponent_bits}, and each extra "
                        f"exponent bit roughly squares the reach."
                        if larger.exponent_bits != smaller.exponent_bits
                        else f"Same field widths — the difference is the "
                        f"bias ({larger.exponent_bias} against "
                        f"{smaller.exponent_bias}) and what the top "
                        f"exponent is spent on."
                    )
                ),
                tag="range_vs_width",
            ),
        ),
        explanation=(
            f"{larger.label}: "
            f"{numbers.exact_decimal(larger.max_finite)} against "
            f"{numbers.exact_decimal(smaller.max_finite)}."
        ),
    )


# ---------------------------------------------------------------------------
# Integer quantization templates
# ---------------------------------------------------------------------------

def _symmetric_scale(precision: str, absmax: float) -> Question:

    spec = integer_format(precision)

    scale = absmax / spec.quant_max

    return Question(
        question_id=(
            f"symmetric_scale{SEPARATOR}{precision}{SEPARATOR}{absmax}"
        ),
        template="symmetric_scale",
        module="integer-quantization",
        lesson="symmetric-scale",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"A tensor's largest magnitude is {absmax}. Quantizing to "
            f"{spec.label}, what is the scale?"
        ),
        answer=scale,
        context={
            "precision": precision,
            "absolute_maximum": absmax,
            "quant_min": spec.quant_min,
            "quant_max": spec.quant_max,
        },
        tolerance=1e-9,
        hints=(
            "The scale is what one code step is worth.",
            f"Map the largest magnitude onto the largest code, "
            f"{spec.quant_max}.",
        ),
        misconceptions=(
            Misconception(
                answer=absmax / (spec.quant_max + 1),
                diagnosis=(
                    f"You divided by {spec.quant_max + 1} rather than "
                    f"{spec.quant_max}. The engine's symmetric range is "
                    f"[{spec.quant_min}, {spec.quant_max}], so the largest "
                    f"code is {spec.quant_max}; it gives up the most "
                    f"negative code to keep the range symmetric."
                ),
                tag="code_range",
            ),
            Misconception(
                answer=absmax / (spec.code_count),
                diagnosis=(
                    f"You divided by the number of codes "
                    f"({spec.code_count}) rather than by the largest code "
                    f"({spec.quant_max}). The scale maps a magnitude onto a "
                    f"code value, not onto a count."
                ),
                tag="code_range",
            ),
            Misconception(
                answer=spec.quant_max / absmax,
                diagnosis=(
                    "You inverted the ratio. The scale has the same units as "
                    "the weights — it is what one code is worth — so the "
                    "magnitude goes on top."
                ),
                tag="inverted",
            ),
        ),
        explanation=(
            f"s = absmax / q_max = {absmax} / {spec.quant_max} = {scale!r}."
        ),
    )


def _dequantize_order(precision: str) -> Question:
    """The (q - z) * s versus q * s + z confusion, which was a real bug."""

    spec = integer_format(precision)

    if spec.is_symmetric:
        raise ValueError("This template needs an asymmetric format")

    code = 200 if spec.quant_max >= 200 else spec.quant_max - 2
    zero_point = 128 if spec.quant_max >= 200 else spec.quant_max // 2
    scale = 0.01

    correct = (code - zero_point) * scale

    return Question(
        question_id=f"dequantize_order{SEPARATOR}{precision}",
        template="dequantize_order",
        module="integer-quantization",
        lesson="asymmetric-and-zero-point",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"A {spec.label} payload has scale {scale} and zero point "
            f"{zero_point}. What does code {code} reconstruct to?"
        ),
        answer=correct,
        context={
            "precision": precision,
            "code": code,
            "zero_point": zero_point,
            "scale": scale,
        },
        tolerance=1e-9,
        hints=(
            "The zero point is in code space, not in weight space.",
            "Remove the offset before applying the scale.",
        ),
        misconceptions=(
            Misconception(
                answer=code * scale + zero_point,
                diagnosis=(
                    f"You applied the zero point *after* scaling: "
                    f"q x s + z. The offset lives in code space, so it must "
                    f"be removed before the multiply: (q - z) x s = "
                    f"({code} - {zero_point}) x {scale} = {correct!r}. Your "
                    f"answer is off by {zero_point} x (1 - {scale}), which "
                    f"for a 255-level code can exceed the data's own range. "
                    f"This exact inversion was a real defect in this engine."
                ),
                tag="dequantize_order",
            ),
            Misconception(
                answer=code * scale,
                diagnosis=(
                    "You left the zero point out entirely, which is the "
                    "symmetric formula. An asymmetric payload's codes are "
                    "offset, so ignoring the zero point shifts every value."
                ),
                tag="zero_point_omitted",
            ),
            Misconception(
                answer=(code + zero_point) * scale,
                diagnosis=(
                    "You added the zero point where it should be "
                    "subtracted. Encoding adds it; decoding removes it."
                ),
                tag="zero_point_sign",
            ),
        ),
        explanation=(
            f"(q - z) x s = ({code} - {zero_point}) x {scale} = {correct!r}."
        ),
    )


def _effective_bits(precision: str, group_size: int, elements: int) -> Question:

    spec = integer_format(precision)

    groups = elements // group_size

    payload_bits = elements * spec.bits

    scale_bits = groups * 32

    zero_point_bits = 0 if spec.is_symmetric else groups * 32

    total = payload_bits + scale_bits + zero_point_bits

    answer = total / elements

    return Question(
        question_id=(
            f"effective_bits{SEPARATOR}{precision}{SEPARATOR}"
            f"{group_size}{SEPARATOR}{elements}"
        ),
        template="effective_bits",
        module="memory-analysis",
        lesson="payload-breakdown",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"{elements} weights are quantized to {spec.label} with "
            f"group-wise scaling at group size {group_size}. Scales are "
            f"float32"
            + (
                " and there are no zero points."
                if spec.is_symmetric
                else " and zero points are float32 too."
            )
            + " What is the effective bits per weight?"
        ),
        answer=answer,
        context={
            "precision": precision,
            "group_size": group_size,
            "elements": elements,
            "groups": groups,
            "bits_per_code": spec.bits,
            "is_symmetric": spec.is_symmetric,
        },
        tolerance=1e-6,
        hints=(
            f"There are {elements} / {group_size} = {groups} groups.",
            "Each group carries a 32-bit scale"
            + ("." if spec.is_symmetric else " and a 32-bit zero point."),
            "Total bits over total weights.",
        ),
        misconceptions=(
            Misconception(
                answer=float(spec.bits),
                diagnosis=(
                    f"You gave the nominal width, {spec.bits} bits, and "
                    f"ignored the metadata. The {groups} scales add "
                    f"{scale_bits} bits"
                    + (
                        ""
                        if spec.is_symmetric
                        else f" and the zero points another {zero_point_bits}"
                    )
                    + f", so the effective figure is {answer:.4f}. This is "
                    f"why a 4-bit format does not give an 8x reduction."
                ),
                tag="metadata_ignored",
            ),
            Misconception(
                answer=(payload_bits + scale_bits) / elements
                if not spec.is_symmetric
                else (payload_bits + scale_bits + groups * 32) / elements,
                diagnosis=(
                    "You counted one metadata tensor but not the other. An "
                    "asymmetric format carries a zero point per group as "
                    "well as a scale; a symmetric one carries only the "
                    "scale."
                    if not spec.is_symmetric
                    else "You counted a zero point, but this format is "
                    "symmetric and has none."
                ),
                tag="metadata_count",
            ),
        ),
        explanation=(
            f"({elements} x {spec.bits} + {groups} x 32"
            + ("" if spec.is_symmetric else f" + {groups} x 32")
            + f") / {elements} = {answer:.6f} bits per weight."
        ),
        difficulty="stretch",
    )


# ---------------------------------------------------------------------------
# Error and memory templates
# ---------------------------------------------------------------------------

def _mae_by_hand(seed: int) -> Question:
    """A randomized small tensor, with the error computed by hand."""

    import torch

    generator = torch.Generator().manual_seed(seed)

    original = (torch.randn(6, generator=generator) * 2).tolist()

    reconstructed = [round(value * 4) / 4 for value in original]

    errors = [abs(a - b) for a, b in zip(original, reconstructed)]

    answer = sum(errors) / len(errors)

    return Question(
        question_id=f"mae_by_hand{SEPARATOR}{seed}",
        template="mae_by_hand",
        module="error-analysis",
        lesson="by-hand",
        kind=AnswerKind.NUMERIC,
        prompt=(
            "Compute the mean absolute error between these originals and "
            "their reconstructions."
        ),
        answer=answer,
        context={
            "original": numbers.sequence(original),
            "reconstructed": numbers.sequence(reconstructed),
            "count": len(original),
        },
        tolerance=1e-6,
        hints=(
            "Take the absolute difference of each pair.",
            f"Sum them and divide by {len(original)}.",
        ),
        misconceptions=(
            Misconception(
                answer=sum(a - b for a, b in zip(original, reconstructed))
                / len(original),
                diagnosis=(
                    "You averaged the signed differences, not the absolute "
                    "ones. Positive and negative errors cancel, which makes "
                    "a badly reconstructed tensor look accurate. MAE takes "
                    "the magnitude of each error first."
                ),
                tag="signed_error",
            ),
            Misconception(
                answer=sum(errors),
                diagnosis=(
                    f"You gave the sum of the absolute errors rather than "
                    f"the mean. Divide by the count, {len(original)}."
                ),
                tag="sum_not_mean",
            ),
            Misconception(
                answer=max(errors),
                diagnosis=(
                    "You gave the maximum absolute error, which is a "
                    "different metric. MAE is the average; the maximum is "
                    "the worst single weight."
                ),
                tag="wrong_metric",
            ),
            Misconception(
                answer=math.sqrt(
                    sum(error**2 for error in errors) / len(errors)
                ),
                diagnosis=(
                    "You computed RMSE: the errors were squared before "
                    "averaging and the root taken. RMSE weights large errors "
                    "more heavily; MAE does not square anything."
                ),
                tag="wrong_metric",
            ),
        ),
        explanation=(
            f"sum of |differences| = {sum(errors)!r}, over "
            f"{len(errors)} elements = {answer!r}."
        ),
    )


def _model_footprint(parameter_count: int, precision: str) -> Question:

    resolved = PrecisionType(precision)

    total_bytes = (parameter_count * resolved.bits + 7) // 8

    answer = total_bytes / 1024**3

    return Question(
        question_id=(
            f"model_footprint{SEPARATOR}{parameter_count}{SEPARATOR}"
            f"{precision}"
        ),
        template="model_footprint",
        module="memory-analysis",
        lesson="model-footprint",
        kind=AnswerKind.NUMERIC,
        prompt=(
            f"A model has {parameter_count:,} parameters. Held at "
            f"{resolved.value} ({resolved.bits} bits per weight), how many "
            f"GiB do the weights occupy? Use 1 GiB = 1024^3 bytes."
        ),
        answer=answer,
        context={
            "parameter_count": parameter_count,
            "precision": resolved.value,
            "bits_per_weight": resolved.bits,
        },
        tolerance=1e-4,
        hints=(
            "Parameters times bits gives bits; divide by 8 for bytes.",
            "Then divide by 1024 three times.",
        ),
        misconceptions=(
            Misconception(
                answer=parameter_count * resolved.bits / 1000**3,
                diagnosis=(
                    "You used 1000^3 (a gigabyte) rather than 1024^3 (a "
                    "gibibyte), and may also have skipped the division by 8. "
                    "Check both: bits to bytes, then bytes to GiB."
                ),
                tag="unit_confusion",
            ),
            Misconception(
                answer=total_bytes / 1000**3,
                diagnosis=(
                    "You divided by 1000^3 rather than 1024^3. The "
                    "difference is about 7% at this scale, which is tens of "
                    "gigabytes on a large model."
                ),
                tag="unit_confusion",
            ),
            Misconception(
                answer=parameter_count * resolved.bits / 1024**3,
                diagnosis=(
                    "You divided bits by 1024^3 without converting to bytes "
                    "first. There are 8 bits to a byte, so the answer is 8x "
                    "too large."
                ),
                tag="bits_vs_bytes",
            ),
        ),
        explanation=(
            f"{parameter_count:,} x {resolved.bits} bits / 8 = "
            f"{total_bytes:,} bytes = {answer:.4f} GiB. Weights only: "
            f"activations and the KV cache are extra."
        ),
    )


def _outlier_scale(absmax_ordinary: float, multiplier: float) -> Question:
    """What an outlier does to the scale its neighbours must share."""

    spec = integer_format("int4")

    outlier = absmax_ordinary * multiplier

    scale_without = absmax_ordinary / spec.quant_max
    scale_with = outlier / spec.quant_max

    # An ordinary weight at the old maximum now encodes to this code.
    code = round(absmax_ordinary / scale_with)

    return Question(
        question_id=(
            f"outlier_scale{SEPARATOR}{absmax_ordinary}{SEPARATOR}"
            f"{multiplier}"
        ),
        template="outlier_scale",
        module="outlier-sensitivity",
        lesson="what-an-outlier-costs",
        kind=AnswerKind.INTEGER,
        prompt=(
            f"A group's ordinary weights reach {absmax_ordinary}, and one "
            f"outlier is {multiplier}x that, so {outlier}. Quantizing the "
            f"group to INT4 per-tensor (codes "
            f"[{spec.quant_min}, {spec.quant_max}]), what code does a weight "
            f"of {absmax_ordinary} now receive?"
        ),
        answer=code,
        context={
            "ordinary_maximum": absmax_ordinary,
            "multiplier": multiplier,
            "outlier": outlier,
            "quant_max": spec.quant_max,
            "scale_without_outlier": scale_without,
            "scale_with_outlier": scale_with,
        },
        hints=(
            "The scale is set by the largest magnitude in the group, which "
            "is now the outlier.",
            f"s = {outlier} / {spec.quant_max} = {scale_with!r}.",
            "Then round the ordinary weight divided by that scale.",
        ),
        misconceptions=(
            Misconception(
                answer=spec.quant_max,
                diagnosis=(
                    f"You used the scale the group would have had *without* "
                    f"the outlier. The outlier is in the group, so it sets "
                    f"the scale: {outlier} / {spec.quant_max} = "
                    f"{scale_with!r}, not {scale_without!r}. The ordinary "
                    f"weight therefore drops from code {spec.quant_max} to "
                    f"code {code} — it has lost "
                    f"{spec.quant_max - code} of its "
                    f"{spec.quant_max} levels of resolution, and that is "
                    f"what an outlier costs its neighbours."
                ),
                tag="outlier_scale",
            ),
            Misconception(
                answer=round(absmax_ordinary / scale_with) + 1,
                diagnosis=(
                    "Close — check the rounding. The code is the rounded "
                    "quotient, and rounding half-to-even applies."
                ),
                tag="rounding",
            ),
        ),
        explanation=(
            f"The outlier sets s = {outlier} / {spec.quant_max} = "
            f"{scale_with!r}. Then {absmax_ordinary} / {scale_with!r} "
            f"rounds to {code}, against {spec.quant_max} without the "
            f"outlier."
        ),
        difficulty="stretch",
    )


def _granularity_groups(
    channels: int, elements_per_channel: int, group_size: int
) -> Question:
    """Intermediate-step question about layout."""

    groups_per_channel = math.ceil(elements_per_channel / group_size)

    answer = groups_per_channel * channels

    padding = (
        groups_per_channel * group_size - elements_per_channel
    ) * channels

    return Question(
        question_id=(
            f"granularity_groups{SEPARATOR}{channels}{SEPARATOR}"
            f"{elements_per_channel}{SEPARATOR}{group_size}"
        ),
        template="granularity_groups",
        module="granularity",
        lesson="layout-and-padding",
        kind=AnswerKind.INTEGER,
        prompt=(
            f"A tensor has {channels} channels of {elements_per_channel} "
            f"elements each. With group-wise scaling at group size "
            f"{group_size}, how many scales are stored?"
        ),
        answer=answer,
        context={
            "channels": channels,
            "elements_per_channel": elements_per_channel,
            "group_size": group_size,
            "total_elements": channels * elements_per_channel,
        },
        hints=(
            "Groups never span two channels.",
            f"Each channel needs ceil({elements_per_channel} / "
            f"{group_size}) groups.",
        ),
        misconceptions=(
            Misconception(
                answer=(channels * elements_per_channel) // group_size,
                diagnosis=(
                    f"You divided the total element count by the group size, "
                    f"which lets a group span two channels. Groups are "
                    f"within a channel, so each channel rounds *up* "
                    f"independently: ceil({elements_per_channel} / "
                    f"{group_size}) = {groups_per_channel} per channel, "
                    f"times {channels} channels = {answer}."
                    + (
                        f" The rounding up is also where the "
                        f"{padding} padded elements come from."
                        if padding
                        else ""
                    )
                ),
                tag="group_spanning",
            ),
            Misconception(
                answer=elements_per_channel // group_size * channels,
                diagnosis=(
                    f"You rounded down instead of up. A channel of "
                    f"{elements_per_channel} elements at group size "
                    f"{group_size} needs {groups_per_channel} groups, with "
                    f"the last one padded."
                ),
                tag="rounding_direction",
            ),
            Misconception(
                answer=channels,
                diagnosis=(
                    "That is the per-channel scale count. Group-wise scaling "
                    "subdivides each channel further, so there are more "
                    "scales than channels."
                ),
                tag="granularity_confusion",
            ),
        ),
        explanation=(
            f"ceil({elements_per_channel} / {group_size}) = "
            f"{groups_per_channel} groups per channel, x {channels} "
            f"channels = {answer} scales."
        ),
    )


# ---------------------------------------------------------------------------
# The template registry
# ---------------------------------------------------------------------------

TEMPLATES = {
    "max_exponent_field": _max_exponent_field,
    "stored_exponent": _stored_exponent,
    "significand_value": _significand_value,
    "max_finite": _max_finite_question,
    "decode_bits": _decode_bits,
    "encode_to_bits": _encode_to_bits,
    "bias_formula": _bias_formula,
    "format_comparison": _format_comparison,
    "symmetric_scale": _symmetric_scale,
    "dequantize_order": _dequantize_order,
    "effective_bits": _effective_bits,
    "mae_by_hand": _mae_by_hand,
    "model_footprint": _model_footprint,
    "outlier_scale": _outlier_scale,
    "granularity_groups": _granularity_groups,
}

# How each template's parameters are parsed back out of a question id, so a
# submitted answer can be checked by regenerating the question.
PARAMETER_TYPES = {
    "max_exponent_field": (str,),
    "stored_exponent": (str, int),
    "significand_value": (str,),
    "max_finite": (str,),
    "decode_bits": (str, int),
    "encode_to_bits": (str, int),
    "bias_formula": (str,),
    "format_comparison": (str, str),
    "symmetric_scale": (str, float),
    "dequantize_order": (str,),
    "effective_bits": (str, int, int),
    "mae_by_hand": (int,),
    "model_footprint": (int, str),
    "outlier_scale": (float, float),
    "granularity_groups": (int, int, int),
}


def question(question_id: str) -> Question:
    """Rebuild a question from its identifier.

    This is what makes the engine stateless: the identifier carries the
    template and its arguments, so nothing needs storing between asking and
    answering.
    """

    parts = question_id.split(SEPARATOR)

    template = parts[0]

    if template not in TEMPLATES:
        raise ValueError(
            f"Unknown question template {template!r}; available: "
            f"{', '.join(sorted(TEMPLATES))}"
        )

    types = PARAMETER_TYPES[template]

    arguments = parts[1:]

    if len(arguments) != len(types):
        raise ValueError(
            f"{template} takes {len(types)} parameter(s), got "
            f"{len(arguments)}"
        )

    try:
        converted = [
            caster(argument) for caster, argument in zip(types, arguments)
        ]

    except ValueError:
        raise ValueError(
            f"Could not parse the parameters of {question_id!r}"
        ) from None

    return TEMPLATES[template](*converted)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

# A deterministic bank, indexed so a module's questions can be listed.
def _bank() -> list[str]:
    """Every question identifier the engine can produce, in a stable order."""

    identifiers: list[str] = []

    for precision in FLOAT_FORMAT_ORDER:

        value = precision.value

        identifiers.append(f"max_exponent_field{SEPARATOR}{value}")
        identifiers.append(f"max_finite{SEPARATOR}{value}")
        identifiers.append(f"bias_formula{SEPARATOR}{value}")
        identifiers.append(f"significand_value{SEPARATOR}{value}")

        spec = float_format(value)

        identifiers.append(
            f"stored_exponent{SEPARATOR}{value}{SEPARATOR}"
            f"{min(5, spec.max_unbiased_exponent)}"
        )

        if spec.total_bits <= 8:

            for code in _teaching_codes(spec):
                identifiers.append(
                    f"decode_bits{SEPARATOR}{value}{SEPARATOR}{code}"
                )
                identifiers.append(
                    f"encode_to_bits{SEPARATOR}{value}{SEPARATOR}{code}"
                )

    for left, right in (
        ("fp8_e4m3", "fp8_e5m2"),
        ("fp8_e4m3", "fp8_e4m3fnuz"),
        ("fp16", "bf16"),
        ("fp8_e5m2", "fp8_e5m2fnuz"),
    ):
        identifiers.append(
            f"format_comparison{SEPARATOR}{left}{SEPARATOR}{right}"
        )

    for precision in INTEGER_PRECISIONS:

        for absmax in (1.0, 2.5, 0.125):
            identifiers.append(
                f"symmetric_scale{SEPARATOR}{precision.value}"
                f"{SEPARATOR}{absmax}"
            )

        if not integer_format(precision).is_symmetric:
            identifiers.append(
                f"dequantize_order{SEPARATOR}{precision.value}"
            )

        for group_size, elements in ((64, 1024), (128, 4096), (32, 1024)):
            identifiers.append(
                f"effective_bits{SEPARATOR}{precision.value}"
                f"{SEPARATOR}{group_size}{SEPARATOR}{elements}"
            )

    for seed in range(1, 11):
        identifiers.append(f"mae_by_hand{SEPARATOR}{seed}")

    for count in (7_000_000_000, 70_000_000_000, 494_032_768):
        for precision in ("fp16", "int8", "int4"):
            identifiers.append(
                f"model_footprint{SEPARATOR}{count}{SEPARATOR}{precision}"
            )

    for multiplier in (10.0, 50.0, 100.0):
        identifiers.append(
            f"outlier_scale{SEPARATOR}1.0{SEPARATOR}{multiplier}"
        )

    for channels, width, group in (
        (64, 128, 32),
        (1024, 1001, 32),
        (16, 100, 64),
        (32, 256, 128),
    ):
        identifiers.append(
            f"granularity_groups{SEPARATOR}{channels}{SEPARATOR}"
            f"{width}{SEPARATOR}{group}"
        )

    return identifiers


def _teaching_codes(spec: FloatFormat) -> list[int]:
    """Codes worth asking about: a normal, a subnormal, and a special."""

    codes = []

    # A mid-range normal value.
    codes.append(
        (spec.exponent_bias << spec.mantissa_bits) | (spec.max_mantissa_field // 2)
    )

    # A subnormal.
    codes.append(1)

    # The largest finite value.
    from custom_lllm_infereence_engine.learning_lab.adapters.derivations import (
        _max_finite_code,
    )

    codes.append(_max_finite_code(spec))

    return [code for code in codes if 0 <= code < spec.total_codes]


QUESTION_BANK = _bank()


def available(module: str | None = None, lesson: str | None = None) -> list[str]:
    """Question identifiers, optionally narrowed to a module or lesson."""

    if module is None and lesson is None:
        return list(QUESTION_BANK)

    selected = []

    for identifier in QUESTION_BANK:

        item = question(identifier)

        if module is not None and item.module != module:
            continue

        if lesson is not None and item.lesson != lesson:
            continue

        selected.append(identifier)

    return selected


def generate(
    module: str | None = None,
    lesson: str | None = None,
    count: int = 5,
    seed: int = 0,
) -> list[Question]:
    """A deterministic selection of questions.

    Deterministic in the seed, so the same seed gives the same set and a
    session can be resumed or shared. Not random in the sense of
    unreproducible.
    """

    import random

    from custom_lllm_infereence_engine.learning_lab import limits

    if count < 1:
        raise ValueError("count must be at least 1")

    if count > limits.MAX_QUESTIONS_PER_REQUEST:
        raise limits.LimitExceeded(
            "question count", count, limits.MAX_QUESTIONS_PER_REQUEST
        )

    pool = available(module, lesson)

    if not pool:
        raise ValueError(
            f"No questions are registered for module={module!r}, "
            f"lesson={lesson!r}"
        )

    chooser = random.Random(seed)

    chosen = (
        chooser.sample(pool, count)
        if count <= len(pool)
        else [pool[index % len(pool)] for index in range(count)]
    )

    return [question(identifier) for identifier in chosen]


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------

def check(question_id: str, submitted) -> Verdict:
    """Check an answer and diagnose it.

    The order matters: correctness first, then the known misconceptions in
    the order they are declared, then an honest admission that the mistake
    was not recognised.
    """

    item = question(question_id)

    correct = _is_correct(item, submitted)

    if correct:
        return Verdict(
            question_id=question_id,
            submitted=submitted,
            correct=True,
            diagnosis=None,
            diagnosis_tag=None,
            explanation=item.explanation,
            expected=item.answer,
        )

    for misconception in item.misconceptions:

        if misconception.matches(submitted, item.tolerance):

            return Verdict(
                question_id=question_id,
                submitted=submitted,
                correct=False,
                diagnosis=misconception.diagnosis,
                diagnosis_tag=misconception.tag,
                explanation=item.explanation,
                expected=item.answer,
            )

    return Verdict(
        question_id=question_id,
        submitted=submitted,
        correct=False,
        diagnosis=None,
        diagnosis_tag=None,
        unexplained=True,
        explanation=(
            "That does not match any mistake this question knows how to "
            "recognise, so rather than guess at the reasoning, here is how "
            "the answer is arrived at: "
            + item.explanation
        ),
        expected=item.answer,
    )


def _is_correct(item: Question, submitted) -> bool:

    if item.kind is AnswerKind.MULTIPLE_CHOICE:
        return str(submitted).strip() == str(item.answer)

    if item.kind is AnswerKind.BINARY:
        return _normalize_bits(submitted) == _normalize_bits(item.answer)

    if item.kind is AnswerKind.FORMULA:
        return _normalize_formula(submitted) in {
            _normalize_formula(form)
            for form in item.context.get("accepted_forms", [item.answer])
        }

    if item.kind is AnswerKind.INTEGER:

        try:
            return int(str(submitted).strip()) == int(item.answer)

        except (TypeError, ValueError):
            return False

    if isinstance(item.answer, str):
        return str(submitted).strip().lower() == item.answer.lower()

    try:
        return _close(float(submitted), float(item.answer), item.tolerance)

    except (TypeError, ValueError):
        return False


def _normalize_bits(value) -> str:
    """Compare bit strings ignoring spaces, underscores and a 0b prefix."""

    text = str(value).strip().lower().replace(" ", "").replace("_", "")

    return text.removeprefix("0b")


def _normalize_formula(value) -> str:
    """Compare formulas ignoring whitespace and the ** / ^ spelling."""

    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("**", "^")
        .replace("{", "")
        .replace("}", "")
    )


def misconception_tags() -> list[dict]:
    """Every misconception the bank can diagnose, for the revision view."""

    tags: dict[str, dict] = {}

    for identifier in QUESTION_BANK:

        item = question(identifier)

        for misconception in item.misconceptions:

            entry = tags.setdefault(
                misconception.tag,
                {"tag": misconception.tag, "questions": 0, "modules": set()},
            )

            entry["questions"] += 1
            entry["modules"].add(item.module)

    return [
        {
            "tag": entry["tag"],
            "questions": entry["questions"],
            "modules": sorted(entry["modules"]),
        }
        for entry in sorted(tags.values(), key=lambda item: item["tag"])
    ]


def statistics() -> dict:
    """What the bank contains, for the API to publish."""

    by_module: dict[str, int] = {}
    by_kind: dict[str, int] = {}

    diagnosable = 0

    for identifier in QUESTION_BANK:

        item = question(identifier)

        by_module[item.module] = by_module.get(item.module, 0) + 1
        by_kind[item.kind.value] = by_kind.get(item.kind.value, 0) + 1

        diagnosable += len(item.misconceptions)

    return {
        "question_count": len(QUESTION_BANK),
        "by_module": by_module,
        "by_kind": by_kind,
        "diagnosable_misconceptions": diagnosable,
        "misconception_tags": misconception_tags(),
        "note": (
            "Questions are generated from the engine's own format "
            "specifications, so an expected answer cannot drift from the "
            "implementation. Selection is deterministic in a seed rather "
            "than random."
        ),
    }
