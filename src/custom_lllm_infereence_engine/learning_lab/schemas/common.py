"""Shared response shapes.

The envelope below is the integration brief's requirement in one place:
every numerical response carries its inputs, the formula, the intermediate
steps, the result, how that result is represented, an explanation, the
assumptions it rests on, the limitations that apply, and which backend
produced it.

Having it as a model rather than a convention means a handler cannot
accidentally return a bare number, and the OpenAPI schema advertises the
shape so the frontend's generated types include it.
"""

from typing import Any

from pydantic import BaseModel, Field


class NumberModel(BaseModel):
    """A scalar, rendered so JSON can carry it without lying.

    ``value`` is null for anything not finite, and ``special`` names what it
    was. ``exact`` is the full decimal expansion, which for a binary float
    always terminates.
    """

    value: float | None = None
    special: str | None = None
    text: str
    exact: str | None = None


class StepModel(BaseModel):
    """One step of a derivation."""

    index: int
    title: str
    explanation: str
    formula: str | None = None
    substitution: str | None = None
    result: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)


class VerificationModel(BaseModel):
    """Whether a derived figure agrees with the implementation.

    Present on every derivation. A claim that the lesson matches the engine
    is not worth making unless it is checked, so it is checked and reported.
    """

    checked_against: str
    agrees: bool
    expected: NumberModel | None = None


class CalculationEnvelope(BaseModel):
    """The shape every numerical response takes."""

    # What was asked.
    inputs: dict[str, Any]

    # The general rule, as KaTeX.
    formula: str | None = None

    # The working.
    steps: list[StepModel] = Field(default_factory=list)

    # The answer, in whatever shape the calculation produces.
    result: dict[str, Any]

    # The answer as a number, where there is a single one.
    value: NumberModel | None = None

    explanation: str

    assumptions: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    # Which device and which code path produced this, where it matters.
    backend: dict[str, Any] | None = None

    verification: VerificationModel | None = None


class ErrorResponse(BaseModel):
    """What a refused request returns."""

    detail: str
    kind: str = "error"
    limit: dict[str, Any] | None = None


def envelope(
    inputs: dict,
    result: dict,
    explanation: str,
    formula: str | None = None,
    steps: list | None = None,
    value: dict | None = None,
    assumptions: tuple | list = (),
    limitations: tuple | list = (),
    backend: dict | None = None,
    verification: dict | None = None,
) -> dict:
    """Build an envelope as plain data.

    Returns a dict rather than the model so handlers stay cheap; FastAPI
    validates it against ``CalculationEnvelope`` on the way out.
    """

    return {
        "inputs": inputs,
        "formula": formula,
        "steps": steps or [],
        "result": result,
        "value": value,
        "explanation": explanation,
        "assumptions": list(assumptions),
        "limitations": list(limitations),
        "backend": backend,
        "verification": verification,
    }


def from_derivation(derivation: dict, inputs: dict, backend: dict | None = None) -> dict:
    """Turn an adapter's Derivation dict into an envelope."""

    return envelope(
        inputs=inputs,
        formula=next(
            (
                step["formula"]
                for step in derivation["steps"]
                if step.get("formula")
            ),
            None,
        ),
        steps=derivation["steps"],
        result={
            "conclusion": derivation["conclusion"],
            "title": derivation["title"],
            "precision": derivation["precision"],
            "topic": derivation["topic"],
            "step_count": derivation["step_count"],
        },
        value=derivation.get("value"),
        explanation=derivation["conclusion"],
        assumptions=derivation.get("assumptions", ()),
        limitations=derivation.get("limitations", ()),
        backend=backend,
        verification=derivation.get("verification") or None,
    )
