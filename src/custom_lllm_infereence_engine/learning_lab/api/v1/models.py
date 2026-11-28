"""Model analysis endpoints. Nothing here downloads weights by default."""

from fastapi import APIRouter, HTTPException

from custom_lllm_infereence_engine.learning_lab.adapters import (
    model_weights,
)
from custom_lllm_infereence_engine.learning_lab.config import get_settings
from custom_lllm_infereence_engine.learning_lab.schemas.requests import (
    ModelConfigRequest,
)

router = APIRouter(prefix="/models", tags=["models"])

# A config for the curriculum's model, held as data so the architecture
# lessons work with no network access at all. These are the values from the
# published config.json, and the endpoint says so rather than implying it
# read them from the hub.
QWEN2_5_0_5B_CONFIG = {
    "model_type": "qwen2",
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}


@router.get("/default")
def default_model() -> dict:
    """The curriculum's model, described from a bundled config.

    No request is made to the hub. The configuration is included in the
    application so that every architectural lesson works offline, and the
    provenance is stated here rather than left ambiguous.
    """

    settings = get_settings()

    config = model_weights.config_from_dict(
        settings.model_id, QWEN2_5_0_5B_CONFIG
    )

    return {
        "architecture": model_weights.architecture_from_config(config),
        "provenance": (
            "Values transcribed from the published config.json for "
            f"{settings.model_id} and bundled with the application. No "
            "network request was made, and no weights were loaded."
        ),
        "weights_loaded": False,
        "download_allowed": settings.allow_model_download,
    }


@router.post("/architecture")
def architecture(request: ModelConfigRequest) -> dict:
    """Derive an architecture from a config supplied as data."""

    try:
        config = model_weights.config_from_dict(
            request.model_id, request.config
        )

    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{error}. Supported model types: "
                f"{', '.join(model_weights.supported_model_types())}."
            ),
        ) from None

    return {
        "architecture": model_weights.architecture_from_config(config),
        "weights_loaded": False,
    }


@router.get("/components")
def components() -> dict:
    """The component taxonomy the engine classifies parameters into."""

    return {"components": model_weights.components()}


@router.get("/policy")
def policy() -> dict:
    """Which components a default quantization run leaves alone, and why."""

    return model_weights.default_policy()


@router.get("/classify")
def classify(name: str) -> dict:
    """What the engine makes of one parameter name."""

    if not name.strip():
        raise HTTPException(
            status_code=422, detail="A parameter name is required"
        )

    return model_weights.classify_name(name)


@router.get("/supported-types")
def supported_types() -> dict:

    return {"model_types": model_weights.supported_model_types()}


@router.get("/weights")
def weights() -> dict:
    """Refused unless weight loading has been enabled.

    Kept as an explicit refusal rather than an absent route: the lesson needs
    to be able to say *why* real weights are not available, and what to do
    about it.
    """

    settings = get_settings()

    raise HTTPException(
        status_code=409,
        detail=(
            "Real model weights are not loaded. This application starts "
            "without downloading anything, and loading "
            f"{settings.model_id} fetches roughly a gigabyte. To work with "
            "real weights, use the engine's own opt-in path: "
            "RUN_MODEL_TESTS=1 uv run pytest -q -k loader_integration, or "
            "the benchmark "
            "'uv run python -m custom_lllm_infereence_engine.engine."
            "quantization.benchmarks.benchmark_model_weights "
            "--profile smoke'. Every architectural question is answered "
            "from the config alone at GET /models/default."
        )
        if not settings.allow_model_download
        else (
            "Weight loading is enabled by configuration but is not wired "
            "into this endpoint: it would make an HTTP handler responsible "
            "for a gigabyte download and a multi-second load. Use the "
            "engine's benchmark driver instead."
        ),
    )
