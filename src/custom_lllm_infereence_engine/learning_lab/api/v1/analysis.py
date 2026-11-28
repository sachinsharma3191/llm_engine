"""Error metrics, outliers, memory and performance endpoints."""

from fastapi import APIRouter, HTTPException

from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.adapters import (
    error as error_adapter,
    memory as memory_adapter,
    outliers as outlier_adapter,
    performance as performance_adapter,
    tensors,
)
from custom_lllm_infereence_engine.learning_lab.api.v1.quantization import (
    build_config,
    build_tensor,
)
from custom_lllm_infereence_engine.learning_lab.schemas.requests import (
    ErrorPairRequest,
    GranularityRequest,
    MagnitudeSweepRequest,
    MemoryEstimateRequest,
    OutlierRequest,
    PercentileRequest,
    PerformanceRequest,
    QuantizeRequest,
)
from custom_lllm_infereence_engine.learning_lab.services import execution

metrics_router = APIRouter(prefix="/metrics", tags=["metrics"])

outliers_router = APIRouter(prefix="/outliers", tags=["outliers"])

memory_router = APIRouter(prefix="/memory", tags=["memory"])

performance_router = APIRouter(prefix="/performance", tags=["performance"])


def _bad_request(error: Exception):
    return HTTPException(status_code=422, detail=str(error))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@metrics_router.get("/catalogue")
def catalogue() -> dict:
    """The six metrics, and what each one is blind to."""

    return {"metrics": error_adapter.available_metrics()}


@metrics_router.get("/edge-cases")
def edge_cases() -> dict:
    """Where a metric is undefined, and what the engine returns."""

    return {"cases": error_adapter.edge_cases()}


@metrics_router.post("/compute")
async def compute(request: ErrorPairRequest) -> dict:
    """Metrics for an explicit pair of tensors."""

    if len(request.original) != len(request.reconstructed):
        raise HTTPException(
            status_code=422,
            detail=(
                f"The two tensors have different lengths "
                f"({len(request.original)} and "
                f"{len(request.reconstructed)}); error is elementwise."
            ),
        )

    try:
        original = tensors.from_values(request.original)
        reconstructed = tensors.from_values(request.reconstructed)

        return await execution.run_light(
            error_adapter.compute, original, reconstructed
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@metrics_router.post("/round-trip")
async def round_trip(request: QuantizeRequest) -> dict:
    """Quantize, reconstruct, and report error with memory."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_light(
            error_adapter.analyse_round_trip,
            weights,
            request.precision,
            config,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@metrics_router.post("/per-element")
async def per_element(request: QuantizeRequest) -> dict:
    """Every weight's own error, so the aggregates can be checked."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_light(
            error_adapter.per_element, weights, request.precision, config
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@metrics_router.post("/compare")
async def compare(
    request: QuantizeRequest,
    precisions: str = "int8,int4,nf4,fp8_e4m3",
) -> dict:
    """One tensor through several formats, ranked by each metric."""

    wanted = [item.strip() for item in precisions.split(",") if item.strip()]

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_light(
            error_adapter.compare_formats, weights, wanted, config
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------

@outliers_router.get("/options")
def outlier_options() -> dict:
    """The distributions and placements the engine offers."""

    return outlier_adapter.available_options()


@outliers_router.post("/analyse")
async def analyse(request: OutlierRequest) -> dict:
    """Build a workload, quantize it, split the error."""

    try:
        spec = outlier_adapter.build_spec(
            distribution=request.distribution,
            magnitude_multiplier=request.magnitude_multiplier,
            outlier_percentage=request.outlier_percentage,
            placement=request.placement,
            seed=request.seed,
        )

        device = tensors.resolve_device(request.device)

        config = build_config(request.granularity)

        return await execution.run_light(
            outlier_adapter.analyse,
            spec,
            tuple(request.shape),
            request.precision,
            config,
            device,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@outliers_router.post("/magnitude-sweep")
async def magnitude_sweep(request: MagnitudeSweepRequest) -> dict:
    """Vary only the outlier magnitude. Produces the non-monotonic curve."""

    try:
        device = tensors.resolve_device(request.device)

        config = build_config(request.granularity)

        return await execution.run_heavy(
            outlier_adapter.magnitude_sweep,
            tuple(request.shape),
            request.precision,
            config,
            request.outlier_percentage,
            tuple(request.multipliers),
            request.distribution,
            request.placement,
            request.seed,
            device,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@outliers_router.post("/granularity-defence")
async def granularity_defence(request: OutlierRequest) -> dict:
    """The same outliers against several granularities."""

    try:
        spec = outlier_adapter.build_spec(
            distribution=request.distribution,
            magnitude_multiplier=request.magnitude_multiplier,
            outlier_percentage=request.outlier_percentage,
            placement=request.placement,
            seed=request.seed,
        )

        device = tensors.resolve_device(request.device)

        return await execution.run_heavy(
            outlier_adapter.granularity_defence,
            tuple(request.shape),
            request.precision,
            spec,
            None,
            device,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

@memory_router.post("/analyse")
async def analyse_memory(request: QuantizeRequest) -> dict:
    """Account for every byte of a quantized payload."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_light(
            memory_adapter.analyse, weights, request.precision, config
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@memory_router.post("/estimate-model")
def estimate_model(request: MemoryEstimateRequest) -> dict:
    """Theoretical weight memory. Arithmetic only; allocates nothing.

    Not shape-bounded, deliberately: a 70-billion-parameter estimate is a
    multiplication, and refusing it would make the lesson useless.
    """

    try:
        return memory_adapter.estimate_model(
            request.parameter_count, request.precisions
        )

    except ValueError as error:
        raise _bad_request(error) from None


@memory_router.post("/profile")
async def profile_memory(request: QuantizeRequest) -> dict:
    """Measure what quantizing actually cost at runtime."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_heavy(
            memory_adapter.profile_runtime,
            weights,
            request.precision,
            config,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@memory_router.post("/estimate-against-measurement")
async def estimate_against_measurement(request: QuantizeRequest) -> dict:
    """The payload estimate next to the runtime measurement."""

    try:
        weights = build_tensor(request.tensor, request.values)

        config = build_config(request.granularity)

        return await execution.run_heavy(
            memory_adapter.estimate_against_measurement,
            weights,
            request.precision,
            config,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------

@performance_router.post("/profile")
async def profile(request: PerformanceRequest) -> dict:
    """Time quantize and dequantize, cold start kept separate."""

    try:
        weights = build_tensor(request.tensor, None)

        config = build_config(request.granularity)

        return await execution.run_heavy(
            performance_adapter.profile_quantization,
            weights,
            request.precision,
            config,
            request.warmup_iterations,
            request.iterations,
            request.seed,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@performance_router.post("/compare-devices")
async def compare_devices(request: PerformanceRequest) -> dict:
    """The same work on every device present."""

    try:
        weights = build_tensor(request.tensor, None)

        config = build_config(request.granularity)

        return await execution.run_heavy(
            performance_adapter.compare_devices,
            weights,
            request.precision,
            config,
            request.warmup_iterations,
            request.iterations,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@performance_router.post("/percentiles")
def percentiles(request: PercentileRequest) -> dict:
    """How nearest-rank percentiles behave on a given sample set."""

    try:
        return performance_adapter.percentile_demonstration(request.samples)

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None
