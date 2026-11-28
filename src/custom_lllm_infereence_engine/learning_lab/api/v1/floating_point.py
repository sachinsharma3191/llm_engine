"""The floating-point module's endpoints."""

from fastapi import APIRouter, HTTPException, Query

from custom_lllm_infereence_engine.learning_lab.adapters import (
    derivations,
    floating_point,
    numbers,
    tensors,
)
from custom_lllm_infereence_engine.learning_lab.adapters.formats import (
    CodebookFormat,
    any_format,
    float_format,
)
from custom_lllm_infereence_engine.learning_lab.schemas.common import (
    envelope,
    from_derivation,
)
from custom_lllm_infereence_engine.learning_lab.schemas.requests import (
    CompareFormatsRequest,
    DecodeRequest,
    EncodeRequest,
)
from custom_lllm_infereence_engine.learning_lab.services import execution

router = APIRouter(prefix="/floating-point", tags=["floating-point"])


def _bad_request(error: Exception):

    return HTTPException(status_code=422, detail=str(error))


@router.get("/formats")
def formats() -> dict:
    """Every format the module covers."""

    return {"formats": floating_point.available_formats()}


@router.get("/capability")
def capability_matrix() -> dict:
    """Every format against every device present, by probe."""

    return floating_point.capability_matrix()


@router.get("/compare")
def compare(
    precisions: list[str] = Query(...),
    device: str | None = None,
) -> dict:
    """Formats side by side, on the fields where they disagree."""

    try:
        resolved = tensors.resolve_device(device)

        return floating_point.compare(precisions, resolved)

    except ValueError as error:
        raise _bad_request(error) from None


@router.post("/compare")
def compare_posted(request: CompareFormatsRequest) -> dict:

    try:
        resolved = tensors.resolve_device(request.device)

        return floating_point.compare(request.precisions, resolved)

    except ValueError as error:
        raise _bad_request(error) from None


@router.get("/{precision}")
def describe(precision: str, device: str | None = None) -> dict:
    """One format: specification, key values, specials, capability."""

    try:
        resolved = tensors.resolve_device(device)

        return floating_point.describe(precision, resolved)

    except ValueError as error:
        raise _bad_request(error) from None


@router.get("/{precision}/specials")
def specials(precision: str) -> dict:
    """Every encoding that is not an ordinary finite number."""

    try:
        spec = float_format(precision)

    except ValueError as error:
        raise _bad_request(error) from None

    return {
        "precision": spec.precision.value,
        "specials": floating_point.special_values(spec),
    }


@router.get("/{precision}/representable")
def representable(precision: str) -> dict:
    """Every value a narrow format represents."""

    try:
        spec = float_format(precision)

        return {
            "precision": spec.precision.value,
            **floating_point.representable_values(spec),
        }

    except ValueError as error:
        raise _bad_request(error) from None


@router.get("/{precision}/spacing")
def spacing(precision: str) -> dict:
    """Resolution binade by binade."""

    try:
        spec = float_format(precision)

    except ValueError as error:
        raise _bad_request(error) from None

    return {
        "precision": spec.precision.value,
        **floating_point.spacing_table(spec),
    }


@router.get("/{precision}/derivations")
def derivation_topics(precision: str) -> dict:
    """Which derivations are available for this format."""

    try:
        float_format(precision)

    except ValueError as error:
        raise _bad_request(error) from None

    return {
        "precision": precision,
        "topics": derivations.available_topics(),
    }


@router.get("/{precision}/derivation/{topic}")
def derivation(precision: str, topic: str) -> dict:
    """A step-by-step derivation, navigable one step at a time."""

    try:
        spec = float_format(precision)

        walked = derivations.derive(spec, topic).as_dict()

    except ValueError as error:
        raise _bad_request(error) from None

    return from_derivation(
        walked,
        inputs={"precision": precision, "topic": topic},
        backend={
            "kind": "exact arithmetic",
            "note": (
                "Computed in Python integers and fractions, then checked "
                "against the engine or torch. No device is involved."
            ),
        },
    )


@router.post("/{precision}/encode")
async def encode(precision: str, request: EncodeRequest) -> dict:
    """Encode a value, showing the rounding."""

    try:
        spec = float_format(precision)

    except ValueError as error:
        raise _bad_request(error) from None

    try:
        detail = await execution.run_light(
            floating_point.inspect_value, precision, request.value
        )

    except ValueError as error:
        raise _bad_request(error) from None

    return envelope(
        inputs={"precision": precision, "value": request.value},
        formula=r"v = (-1)^{S} \times (1 + F) \times 2^{E - B}",
        steps=detail["encode_derivation"]["steps"],
        result=detail,
        value=detail["stored"],
        explanation=detail["encode_derivation"]["conclusion"],
        assumptions=detail["encode_derivation"]["assumptions"],
        limitations=detail["encode_derivation"]["limitations"],
        verification=detail["encode_derivation"]["verification"],
        backend={
            "kind": "engine conversion",
            "note": (
                "The rounding is checked against the engine's own codec, or "
                "against torch for the wide formats."
            ),
        },
    )


@router.post("/{precision}/decode")
def decode(precision: str, request: DecodeRequest) -> dict:
    """Decode a bit pattern, field by field."""

    try:
        spec = float_format(precision)

        walked = derivations.decode_derivation(spec, request.code).as_dict()

    except ValueError as error:
        raise _bad_request(error) from None

    return from_derivation(
        walked,
        inputs={"precision": precision, "code": request.code},
        backend={
            "kind": "exact arithmetic",
            "note": "Checked against the engine's decoder, or torch.",
        },
    )


@router.get("/nf4/codebook")
def nf4_codebook() -> dict:
    """NF4's table, which is not a float layout."""

    spec = any_format("nf4")

    if not isinstance(spec, CodebookFormat):
        raise HTTPException(
            status_code=500, detail="nf4 is expected to be a codebook format"
        )

    return floating_point.describe("nf4")
