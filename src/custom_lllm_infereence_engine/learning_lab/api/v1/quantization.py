"""Integer quantization and granularity endpoints."""

import torch
from fastapi import APIRouter, HTTPException

from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import (
    granularity as granularity_adapter,
    integer,
    tensors,
)
from custom_lllm_infereence_engine.learning_lab.schemas.common import envelope
from custom_lllm_infereence_engine.learning_lab.schemas.requests import (
    GranularityRequest,
    QuantizeRequest,
    TensorRequest,
)
from custom_lllm_infereence_engine.learning_lab.services import execution

router = APIRouter(prefix="/quantization", tags=["quantization"])


def _bad_request(error: Exception):

    status = 422

    if isinstance(error, limits.LimitExceeded):
        return HTTPException(
            status_code=status,
            detail=str(error),
        )

    return HTTPException(status_code=status, detail=str(error))


def build_tensor(
    tensor: TensorRequest | None,
    values: list[float] | None,
) -> torch.Tensor:
    """Either an explicit tensor or a generated one, never both."""

    if values is not None and tensor is not None:
        raise ValueError(
            "Supply either 'values' or 'tensor', not both: a generated "
            "tensor and an explicit one would be two different inputs."
        )

    if values is not None:
        return tensors.from_values(values)

    request = tensor or TensorRequest()

    return tensors.build(
        tensors.TensorSpec(
            shape=tuple(request.shape),
            distribution=tensors.Distribution(request.distribution),
            seed=request.seed,
            scale=request.scale,
            device=request.device or "cpu",
        )
    )


def build_config(request: GranularityRequest | None):

    if request is None:
        return None

    return granularity_adapter.build_config(
        request.granularity,
        group_size=request.group_size,
        channel_axis=request.channel_axis,
        scale_dtype=request.scale_dtype,
    )


# ---------------------------------------------------------------------------
# Integer
# ---------------------------------------------------------------------------

@router.get("/integer/formats")
def integer_formats() -> dict:
    """The integer formats, read from the engine's quantizer classes."""

    return {"formats": integer.available_formats()}


@router.post("/integer/derivation")
async def integer_derivation(request: QuantizeRequest) -> dict:
    """Quantize step by step, with every intermediate exposed."""

    try:
        weights = build_tensor(request.tensor, request.values)

        walked = await execution.run_light(
            integer.quantize_derivation, request.precision, weights
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None

    described = walked.as_dict()

    return envelope(
        inputs={
            "precision": request.precision,
            "shape": list(weights.shape),
            "device": str(weights.device),
        },
        formula=(
            r"q_i = \operatorname{clip}\left("
            r"\operatorname{round}\left(\frac{w_i}{s}\right), "
            r"q_{\min}, q_{\max}\right)"
        ),
        steps=described["steps"],
        result={"conclusion": described["conclusion"]},
        value=described["value"],
        explanation=described["conclusion"],
        assumptions=described["assumptions"],
        limitations=described["limitations"],
        verification=described["verification"],
        backend={
            "device": str(weights.device),
            "note": (
                "The scale and the codes come from the engine's own "
                "symmetric_quantize / affine_quantize."
            ),
        },
    )


@router.post("/integer/table")
async def integer_table(request: QuantizeRequest) -> dict:
    """Every weight, its code, its reconstruction and its error."""

    try:
        weights = build_tensor(request.tensor, request.values)

        return await execution.run_light(
            integer.quantize_table, request.precision, weights
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@router.post("/integer/compare-modes")
async def compare_modes(request: QuantizeRequest, bits: int = 8) -> dict:
    """Symmetric against asymmetric on the same tensor."""

    try:
        weights = build_tensor(request.tensor, request.values)

        return await execution.run_light(
            integer.compare_scaling_modes, weights, bits
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


# ---------------------------------------------------------------------------
# Granularity
# ---------------------------------------------------------------------------

@router.get("/granularity/options")
def granularity_options() -> dict:
    """The three granularities and what each costs."""

    return {"granularities": granularity_adapter.available_granularities()}


@router.post("/granularity/layout")
async def layout(
    request: QuantizeRequest,
) -> dict:
    """How the engine carves a tensor up under one configuration."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(
            request.granularity or GranularityRequest()
        )

        return await execution.run_light(
            granularity_adapter.describe_layout, weights, config
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@router.post("/granularity/groups")
async def groups(request: QuantizeRequest, max_groups: int = 64) -> dict:
    """Which weights shared a scale, and what it was."""

    if not 1 <= max_groups <= 512:
        raise HTTPException(
            status_code=422, detail="max_groups must be between 1 and 512"
        )

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity or GranularityRequest())

        return await execution.run_light(
            granularity_adapter.group_view,
            weights,
            request.precision,
            config,
            max_groups,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@router.post("/granularity/sweep")
async def sweep(request: QuantizeRequest) -> dict:
    """The accuracy-against-metadata table."""

    try:
        weights = build_tensor(request.tensor, request.values)

        return await execution.run_heavy(
            granularity_adapter.sweep, weights, request.precision
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@router.post("/granularity/chunking")
async def chunking(
    request: QuantizeRequest, chunk_channels: int = 64
) -> dict:
    """Whether a configuration can be quantized a few channels at a time."""

    if not 1 <= chunk_channels <= 4096:
        raise HTTPException(
            status_code=422,
            detail="chunk_channels must be between 1 and 4096",
        )

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity or GranularityRequest())

        return await execution.run_light(
            granularity_adapter.chunking,
            weights,
            request.precision,
            config,
            chunk_channels,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None
