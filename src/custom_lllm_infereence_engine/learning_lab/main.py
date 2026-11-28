"""The Learning Lab FastAPI application.

Mounted under ``/api/v1/learning``. The namespace is deliberate: the
integration brief allows the educational API to sit at ``/api/v1/*`` when
nothing else is there, and this repository has no existing API — but
namespacing costs nothing now and means a later non-educational API in the
same package cannot collide. The prefix is reported by ``GET /`` and by the
settings endpoint, and the frontend reads it from one place.

Startup opens the learning database and nothing else. In particular it does
**not** load a model, probe every device, or warm any kernel: the application
must come up in a moment and stay that way, and the expensive things are
opt-in per request.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from custom_lllm_infereence_engine.learning_lab import __version__, limits
from custom_lllm_infereence_engine.learning_lab.api.v1 import (
    analysis,
    curriculum,
    floating_point,
    models,
    practice,
    quantization,
    system,
)
from custom_lllm_infereence_engine.learning_lab.config import (
    Settings,
    get_settings,
)
from custom_lllm_infereence_engine.learning_lab.database import session
from custom_lllm_infereence_engine.learning_lab.services import execution

DESCRIPTION = """
An interactive learning layer over this repository's custom inference engine.

Every number this API returns is produced by the engine itself, or derived
from a format specification the engine owns and then checked against it.
Nothing here is a second implementation of a codec, a quantizer or a metric —
`GET /verification` runs that check and reports it.

Two things this API will not do:

* **Claim acceleration.** No format in the engine is computed in: a quantized
  payload is decoded to float32 before any arithmetic. Latency figures here
  are conversion costs, and a faster conversion does not make a model faster.
* **Download a model.** The application starts with no network access and
  answers every architectural question from a bundled config.

A module being complete means its subject can be explored. It does not mean a
production inference capability exists; the engine's own
`docs/IMPLEMENTATION_TRACKER.md` is the authority on that.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. A factory, so tests can supply settings."""

    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        session.initialize(
            settings.database_path, echo=settings.database_echo
        )

        execution.reset()

        yield

        session.reset()

    app = FastAPI(
        title="Inference Engineering Learning Lab",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    prefix = settings.api_prefix

    for router in (
        system.router,
        curriculum.router,
        floating_point.router,
        quantization.router,
        analysis.metrics_router,
        analysis.outliers_router,
        analysis.memory_router,
        analysis.performance_router,
        models.router,
        practice.practice_router,
        practice.progress_router,
        practice.bookmarks_router,
    ):
        app.include_router(router, prefix=prefix)

    @app.exception_handler(limits.LimitExceeded)
    async def _limit_exceeded(request: Request, error: limits.LimitExceeded):
        """A bound was exceeded. 422, with the bound reported."""

        return JSONResponse(
            status_code=422,
            content={
                "detail": str(error),
                "kind": "limit_exceeded",
                "limit": {
                    "what": error.what,
                    "requested": error.requested,
                    "limit": error.limit,
                },
            },
        )

    @app.exception_handler(ValueError)
    async def _value_error(request: Request, error: ValueError):
        """A request that does not make sense. 422, with the reason.

        Mapped centrally so an adapter can raise ValueError with a useful
        message and not have to know HTTP exists.
        """

        return JSONResponse(
            status_code=422,
            content={"detail": str(error), "kind": "invalid_request"},
        )

    @app.get("/", tags=["system"])
    def index() -> dict:
        """Where everything is."""

        return {
            "name": "Inference Engineering Learning Lab",
            "version": __version__,
            "api_prefix": prefix,
            "documentation": "/docs",
            "openapi": "/openapi.json",
            "health": f"{prefix}/health",
            "modules": f"{prefix}/modules",
            "verification": f"{prefix}/verification",
            "endpoint_families": [
                f"{prefix}/modules",
                f"{prefix}/lessons",
                f"{prefix}/floating-point",
                f"{prefix}/quantization",
                f"{prefix}/metrics",
                f"{prefix}/outliers",
                f"{prefix}/memory",
                f"{prefix}/models",
                f"{prefix}/performance",
                f"{prefix}/practice",
                f"{prefix}/progress",
                f"{prefix}/bookmarks",
            ],
        }

    return app


app = create_app()


def run() -> None:
    """Entry point for ``uv run learning-lab``."""

    import uvicorn

    settings = get_settings()

    uvicorn.run(
        "custom_lllm_infereence_engine.learning_lab.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level,
    )


if __name__ == "__main__":
    run()
