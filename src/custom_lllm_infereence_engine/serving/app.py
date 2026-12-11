"""FastAPI application factory. Engine core never imports this module.

Endpoints:
  GET  /health/live        process and runtime thread are alive
  GET  /health/ready       accepting work, with the effective device and dtype
  GET  /v1/models          the served model
  POST /v1/completions     non-streaming JSON, or SSE with ``stream: true``
  POST /v1/chat/completions  only when the tokenizer ships a chat template
  GET  /metrics            Prometheus text
  GET  /v1/reports         names of the operator reports
  GET  /v1/reports/{name}  one report from live state (overview, requests, latency, ...)
  GET  /v1/history/backend recent history samples from the reports directory

Errors use one shape: ``{"error": {"type": ..., "message": ...}}``.
"""

import asyncio
import logging
import os
from dataclasses import replace
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import QueueFullError
from custom_lllm_infereence_engine.observability.recorder import (
    MAX_READ_LIMIT,
    HistoryRecorder,
)
from custom_lllm_infereence_engine.observability.reports import (
    REPORT_NAMES,
    backend_sample,
    build_report,
)
from custom_lllm_infereence_engine.reliability import BreakerOpenError, NotAcceptingError

from .runtime import EngineRuntime, ServiceBundle
from custom_lllm_infereence_engine.observability import Registry

from custom_lllm_infereence_engine.performance_toolkit.loadtest import LoadTestError
from .loadtests import LoadTestBusy, LoadTestRunner
from .schemas import ChatCompletionRequest, ChatEndRequest, CompletionRequest
from .settings import ServingSettings

FINISH_REASONS = {
    FinishReason.EOS: "stop",
    FinishReason.LENGTH: "length",
    FinishReason.CANCELLED: "cancelled",
    FinishReason.TIMEOUT: "timeout",
}


def _is_chat_model(model_id: str, has_template: bool) -> bool:
    from .catalog import find

    entry = find(model_id)
    return entry.chat if entry is not None else has_template


def _chat_choice(choice: dict, streaming: bool) -> dict:
    """Chat clients read ``message`` (JSON) or ``delta`` (SSE) rather than ``text``."""
    text = choice.pop("text", "")
    if streaming:
        choice["delta"] = {"content": text} if text else {}
    else:
        choice["message"] = {"role": "assistant", "content": text}
    return choice


class ApiError(Exception):
    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.message = message


def _error(status: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"type": kind, "message": message}}, status_code=status
    )


def create_app(
    settings: ServingSettings | None = None,
    *,
    builder: Callable[[ServingSettings], ServiceBundle] | None = None,
) -> FastAPI:
    settings = settings or ServingSettings()
    if builder is None:
        from .builder import build_default_bundle

        builder = build_default_bundle

    from ..model_service.store import open_store

    store = open_store(settings.state_db)
    store.mark_interrupted()
    state: dict = {
        "runtime": None,
        "semaphore": None,
        "startup_error": None,
        "switching": False,
    }

    # Requests in flight, grouped by the chat they belong to. chat_end cancels one chat's group.
    active_chats: dict[str, set[str]] = {}

    def _forget(chat_id: str | None, req_id: str) -> None:
        if chat_id is None:
            return
        ids = active_chats.get(chat_id)
        if ids is None:
            return
        ids.discard(req_id)
        if not ids:
            active_chats.pop(chat_id, None)

    recorder = (
        HistoryRecorder(settings.reports_dir, "backend") if settings.reports_dir else None
    )

    async def sample_now() -> dict | None:
        """Read the overview on the engine thread and append one history line."""
        current = state["runtime"]
        if current is None or state["switching"] or recorder is None:
            return None
        service = current.bundle.service
        model_id = current.bundle.model_id
        report = await asyncio.wait_for(
            asyncio.wrap_future(
                current.call(lambda: build_report(service, "overview", model_id))
            ),
            timeout=10.0,
        )
        record = backend_sample(report)
        await asyncio.to_thread(recorder.append, record)
        return record

    async def sample_forever() -> None:
        while True:
            await asyncio.sleep(settings.report_sample_seconds)
            try:
                await sample_now()
            except Exception as exc:  # noqa: BLE001 - a missed sample must not stop the sampler
                logging.getLogger(__name__).warning("report sample skipped: %s", exc)

    state["sample_now"] = sample_now

    async def load() -> None:
        """Build the engine in the background so health endpoints answer while it loads."""
        try:
            # The last successfully loaded model wins over the configured default.
            persisted = store.get_state("active_model")
            bundle = await asyncio.to_thread(
                builder, replace(settings, model_id=persisted or settings.model_id)
            )
            state["runtime"] = EngineRuntime(bundle)
            state["semaphore"] = asyncio.Semaphore(settings.max_concurrent_requests)
        except Exception as exc:  # noqa: BLE001 - reported by readiness, never hidden
            state["startup_error"] = f"{type(exc).__name__}: {exc}"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loader = asyncio.create_task(load())
        state["loader"] = loader
        sampler = None
        if recorder is not None and settings.report_sample_seconds > 0:
            sampler = asyncio.create_task(sample_forever())
        yield
        if sampler is not None:
            sampler.cancel()
        if not loader.done():
            loader.cancel()
        if state["runtime"] is not None:
            state["runtime"].stop()

    app = FastAPI(title="custom-lllm-infereence-engine", lifespan=lifespan)
    app.state.engine = state

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return _error(exc.status, exc.kind, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        message = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
        )
        return _error(400, "invalid_request", message)

    def runtime() -> EngineRuntime:
        current = state["runtime"]
        if state["switching"]:
            raise ApiError(
                503, "switching_model", "the model is being switched; retry shortly"
            )
        if current is None:
            raise ApiError(
                503, "not_ready", state["startup_error"] or "engine is starting"
            )
        return current

    def release() -> None:
        """Drain and stop the running engine. New requests get 503 until the next install."""
        state["switching"] = True
        old = state["runtime"]
        state["runtime"] = None
        if old is not None:
            old.call(old.bundle.service.drain).result(timeout=600)
            old.stop()

    def install(bundle) -> None:
        state["runtime"] = EngineRuntime(bundle)
        state["semaphore"] = asyncio.Semaphore(settings.max_concurrent_requests)

    def finish() -> None:
        state["switching"] = False

    def active_model() -> str | None:
        current = state["runtime"]
        return current.bundle.model_id if current is not None else None

    from .cache import open_cache
    from .models import ModelManager, ModelRequestError

    cache = open_cache(settings.cache_url)

    manager = ModelManager(
        settings,
        builder,
        store=store,
        install=install,
        release=release,
        active=active_model,
        finish=finish,
        cache=cache,
    )
    state["manager"] = manager

    @app.get("/v1/status")
    async def status():
        """One view for the console: what is active, what is in flight, and what the services can reach."""
        import json as _json
        import shutil

        from huggingface_hub.constants import HF_HUB_CACHE

        current = state["runtime"]
        last = store.get_state("last_switch")
        disk = shutil.disk_usage(HF_HUB_CACHE) if os.path.isdir(HF_HUB_CACHE) else None
        return {
            "active": current.bundle.model_id if current else None,
            "loading": manager.loading,
            "last_error": manager.last_error,
            "state_db": {"backend": store.backend_name, "reachable": store.ping()},
            "cache": {"enabled": settings.cache_url is not None, "reachable": cache.ping()},
            "disk": (
                {"free_bytes": disk.free, "total_bytes": disk.total} if disk else None
            ),
            "last_switch": _json.loads(last) if last else None,
            "recent_jobs": [
                {k: job[k] for k in ("id", "kind", "model_id", "status", "progress", "error", "created", "finished")}
                for job in store.list_jobs(limit=8)
            ],
        }

    @app.get("/v1/catalog")
    async def catalog():
        current = state["runtime"]
        active = current.bundle.model_id if current else None
        return {
            "active": active,
            "loading": manager.loading,
            "last_error": manager.last_error,
            "models": manager.catalog(active),
        }

    @app.post("/admin/models/download")
    async def download_model(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        body = await request.json()
        try:
            job = manager.download((body or {}).get("model_id", ""))
        except ModelRequestError as exc:
            raise ApiError(400, "invalid_request", str(exc)) from exc
        return JSONResponse(
            {"job_id": job["id"], "status": job["status"], "model_id": job["model_id"]},
            status_code=202,
        )

    @app.post("/admin/models/load")
    async def load_model(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        body = await request.json()
        try:
            job = manager.load((body or {}).get("model_id", ""))
        except ModelRequestError as exc:
            conflict = "already loading" in str(exc)
            raise ApiError(
                409 if conflict else 400,
                "conflict" if conflict else "invalid_request",
                str(exc),
            ) from exc
        return JSONResponse(
            {"job_id": job["id"], "status": job["status"], "model_id": job["model_id"]},
            status_code=202,
        )

    @app.post("/admin/models/delete")
    async def delete_model(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        body = await request.json()
        from .models import ModelConflictError, ModelNotFoundError

        try:
            freed = manager.delete((body or {}).get("model_id", ""))
        except ModelRequestError as exc:
            raise ApiError(400, "invalid_request", str(exc)) from exc
        except ModelConflictError as exc:
            raise ApiError(409, "conflict", str(exc)) from exc
        except ModelNotFoundError as exc:
            raise ApiError(404, "not_found", str(exc)) from exc
        return {"model_id": (body or {}).get("model_id"), "freed_bytes": freed}

    @app.get("/admin/models/jobs/{job_id}")
    async def job_status(job_id: str):
        job = manager.job(job_id)
        if job is None:
            raise ApiError(404, "not_found", "unknown job")
        return {
            "job_id": job["id"],
            "kind": job["kind"],
            "model_id": job["model_id"],
            "status": job["status"],
            "progress": job["progress"],
            "error": job["error"],
        }

    @app.get("/health/live")
    async def live():
        current = state["runtime"]
        if current is None and state["startup_error"] is None:
            return JSONResponse({"live": True, "state": "starting"})
        alive = current is not None and current.alive
        return JSONResponse({"live": alive}, status_code=200 if alive else 503)

    @app.get("/health/ready")
    async def ready():
        current = state["runtime"]
        if current is None:
            return JSONResponse(
                {"ready": False, "reasons": [state["startup_error"] or "starting"]},
                status_code=503,
            )
        health = current.bundle.service.health()
        body = {
            **health,
            "model": current.bundle.model_id,
            "device": current.bundle.device,
            "dtype": current.bundle.dtype,
        }
        return JSONResponse(body, status_code=200 if health["ready"] else 503)

    @app.get("/v1/models")
    async def models():
        current = runtime()
        return {
            "object": "list",
            "data": [
                {
                    "id": current.bundle.model_id,
                    "object": "model",
                    "owned_by": "local",
                    "chat_template": bool(
                        getattr(
                            current.bundle.tokenizer.tokenizer, "chat_template", None
                        )
                    ),
                    # Chat-tuned models use the chat endpoint. A base model can carry a chat
                    # template yet degenerate under it, so the catalog's tuning decides.
                    "chat": _is_chat_model(
                        current.bundle.model_id,
                        bool(
                            getattr(
                                current.bundle.tokenizer.tokenizer,
                                "chat_template",
                                None,
                            )
                        ),
                    ),
                    "device": current.bundle.device,
                    "dtype": current.bundle.dtype,
                }
            ],
        }

    def admin_guard(token: str | None) -> None:
        if settings.admin_token is None:
            raise ApiError(404, "not_found", "admin endpoints are disabled")
        if token != settings.admin_token:
            raise ApiError(401, "unauthorized", "missing or invalid admin token")

    loadtests = LoadTestRunner(
        Path(settings.reports_dir or "var/reports") / "loadtests", settings.loadtest_target
    )

    @app.post("/admin/loadtests", status_code=202)
    async def start_loadtest(request: Request):
        """Start one load test in the background. One at a time; the result is read back by id."""
        admin_guard(request.headers.get("x-admin-token"))
        try:
            body = await request.json()
        except ValueError:
            raise ApiError(400, "invalid_request", "the body must be JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "invalid_request", "the body must be a JSON object")
        try:
            return loadtests.start(body)
        except LoadTestError as exc:
            raise ApiError(422, "invalid_loadtest", str(exc)) from None
        except LoadTestBusy as exc:
            raise ApiError(409, "busy", str(exc)) from None

    @app.get("/admin/loadtests")
    async def list_loadtests(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        return {"runs": loadtests.list()}

    @app.get("/admin/loadtests/{run_id}")
    async def get_loadtest(run_id: str, request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        status = loadtests.status(run_id)
        if status is None:
            raise ApiError(404, "not_found", "unknown load test")
        return status

    @app.get("/admin/loadtests/{run_id}/summary")
    async def loadtest_summary(run_id: str, request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        text = loadtests.summary(run_id)
        if text is None:
            raise ApiError(404, "not_found", "no summary for this load test")
        return PlainTextResponse(text, media_type="text/markdown")

    @app.post("/admin/drain")
    async def drain(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        current = runtime()
        summary = await asyncio.wrap_future(current.call(current.bundle.service.drain))
        return summary

    @app.post("/admin/resume")
    async def resume(request: Request):
        admin_guard(request.headers.get("x-admin-token"))
        current = runtime()
        await asyncio.wrap_future(current.call(current.bundle.service.resume))
        return {"state": current.bundle.service.state.value}

    @app.get("/metrics")
    async def metrics(request: Request):
        service = runtime().bundle.service
        service.refresh_process_gauges()
        # Exemplars exist only in OpenMetrics; a plain Prometheus text scrape gets no exemplars.
        if "application/openmetrics-text" in request.headers.get("accept", ""):
            return PlainTextResponse(
                service.registry.render(openmetrics=True),
                media_type=Registry.OPENMETRICS_CONTENT_TYPE,
            )
        return PlainTextResponse(service.registry.render())

    @app.get("/v1/observability/links")
    async def observability_links():
        """Where the monitoring tools live. A null entry means that tool is not deployed."""
        return {
            "prometheus": settings.prometheus_url,
            "grafana": settings.grafana_url,
            "langfuse": settings.langfuse_url,
            "jaeger": settings.jaeger_url,
            "metrics": "/metrics",
            "reports": "/v1/reports",
        }

    @app.get("/v1/reports")
    async def reports_index():
        return {"reports": list(REPORT_NAMES)}

    @app.get("/v1/reports/{name}")
    async def report(name: str):
        if name not in REPORT_NAMES:
            raise ApiError(404, "not_found", f"unknown report {name!r}")
        current = runtime()
        service = current.bundle.service
        model_id = current.bundle.model_id
        return await asyncio.wrap_future(
            current.call(lambda: build_report(service, name, model_id))
        )

    @app.get("/v1/history/{layer}")
    async def history(layer: str, limit: int = Query(720, ge=1, le=MAX_READ_LIMIT)):
        if layer != "backend":
            raise ApiError(404, "not_found", f"no history for layer {layer!r}")
        if recorder is None:
            return {"layer": layer, "enabled": False, "samples": []}
        rows = await asyncio.to_thread(recorder.read_last, limit)
        return {"layer": layer, "enabled": True, "samples": rows}

    def build_request(text: str, body) -> InferenceRequest:
        if len(text) > settings.max_prompt_chars:
            raise ApiError(
                400,
                "invalid_request",
                f"prompt exceeds {settings.max_prompt_chars} characters",
            )
        if body.max_tokens > settings.max_new_tokens_limit:
            raise ApiError(
                400,
                "invalid_request",
                f"max_tokens exceeds {settings.max_new_tokens_limit}",
            )
        return InferenceRequest(
            prompt=text,
            request_id=f"cmpl-{uuid.uuid4().hex}",
            sampling_params=SamplingParams(
                temperature=body.temperature,
                top_k=body.top_k,
                top_p=body.top_p,
                max_new_tokens=body.max_tokens,
            ),
        )

    async def admit(body, text: str):
        """Take a concurrency slot and submit. The caller releases the slot when the response ends."""
        try:
            current = runtime()
        except ApiError:
            # Inference refused while the model is switching: a client-visible failure of
            # the engine service. Other routes share runtime() and are not counted here.
            if state["runtime"] is not None:
                state["runtime"].bundle.service.record_http("switching_model")
            raise
        service = current.bundle.service
        semaphore = state["semaphore"]
        if semaphore.locked():
            service.record_http("overloaded")
            raise ApiError(429, "overloaded", "too many concurrent requests")
        await semaphore.acquire()
        try:
            req = build_request(text, body)
            deadline = body.timeout_seconds or settings.default_deadline_seconds
            stream = await current.submit(
                req,
                seed=body.seed,
                deadline_seconds=deadline,
                loop=asyncio.get_running_loop(),
            )
        except QueueFullError as exc:
            semaphore.release()
            service.record_http("overloaded")
            raise ApiError(429, "overloaded", str(exc)) from exc
        except BreakerOpenError as exc:
            semaphore.release()
            service.record_http("breaker_open")
            raise ApiError(503, "breaker_open", str(exc)) from exc
        except NotAcceptingError as exc:
            semaphore.release()
            service.record_http("draining")
            raise ApiError(503, "draining", str(exc)) from exc
        except ApiError as exc:
            semaphore.release()
            service.record_http("engine_error" if exc.status >= 500 else "invalid")
            raise
        except ValueError as exc:
            # Prompt plus requested reply does not fit the model's context. A client error, not a crash.
            semaphore.release()
            service.record_http("invalid")
            raise ApiError(400, "context_exceeded", str(exc)) from exc
        except BaseException:
            semaphore.release()
            raise
        chat_id = getattr(body, "chat_id", None)
        if chat_id is not None:
            active_chats.setdefault(chat_id, set()).add(req.request_id)
        return req.request_id, stream, current

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        return await _respond(request, body, body.prompt, "text_completion")

    async def _respond(request: Request, body, text: str, kind: str):
        req_id, stream, current = await admit(body, text)
        created = int(time.time())
        model_id = current.bundle.model_id
        semaphore = state["semaphore"]
        if body.stream:
            return StreamingResponse(
                _release_after(
                    _sse(request, stream, req_id, current, kind, created, model_id),
                    semaphore,
                    stream,
                    req_id,
                    current,
                    getattr(body, "chat_id", None),
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        finished = False
        service = current.bundle.service
        try:
            tokens: list[int] = []
            parts: list[str] = []
            idle = settings.stream_idle_timeout_seconds
            while True:
                try:
                    item = await asyncio.wait_for(stream.queue.get(), timeout=idle)
                except asyncio.TimeoutError:
                    await current.cancel(req_id)
                    finished = True
                    service.record_http("timeout")
                    raise ApiError(
                        504, "timeout", "no progress within the idle timeout"
                    )
                if item[0] == "token":
                    tokens.append(item[1])
                    parts.append(item[2])
                    continue
                _, reason, tail, error = item
                parts.append(tail)
                finished = True
                break
        finally:
            if not finished:
                current.cancel_nowait(req_id)  # the client went away mid-request
                service.record_http("client_cancelled")
            _forget(getattr(body, "chat_id", None), req_id)
            semaphore.release()
        if reason is FinishReason.FAILED:
            service.record_http("engine_error")
            raise ApiError(500, "engine_error", error or "generation failed")
        service.record_http("ok")
        prompt_tokens = len(current.bundle.tokenizer.encode(text).input_ids)
        choices = [
            {
                "index": 0,
                "text": "".join(parts),
                "finish_reason": FINISH_REASONS[reason],
                "token_ids": tokens,
            }
        ]
        if kind == "chat.completion":
            choices = [_chat_choice(choices[0], streaming=False)]
        return {
            "id": req_id,
            "object": kind,
            "created": created,
            "model": model_id,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(tokens),
                "total_tokens": prompt_tokens + len(tokens),
            },
        }

    async def _release_after(events, semaphore, stream, req_id, current, chat_id=None):
        """Own the concurrency slot for the stream's life. Any early end cancels the request.

        Cancellation here is fire-and-forget: this runs while the connection is
        already gone, and awaiting inside a closing generator is not reliable.
        """
        try:
            async for chunk in events:
                yield chunk
        finally:
            if not stream.finished:
                current.cancel_nowait(req_id)
                current.bundle.service.record_http("client_cancelled")
            _forget(chat_id, req_id)
            semaphore.release()

    async def _sse(request, stream, req_id, current, kind, created, model_id):
        def frame(payload: dict | str, event: str | None = None) -> str:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            prefix = f"event: {event}\n" if event else ""
            return f"{prefix}data: {data}\n\n"

        idle = settings.stream_idle_timeout_seconds
        service = current.bundle.service
        emitted = 0
        while True:
            try:
                item = await asyncio.wait_for(stream.queue.get(), timeout=idle)
            except asyncio.TimeoutError:
                # The engine went silent. Cancel the request and end the stream cleanly
                # so the browser is told, instead of waiting on a connection forever.
                stream.finished = True
                current.cancel_nowait(req_id)
                service.record_http("partial_stream" if emitted else "timeout")
                yield frame(
                    {
                        "type": "timeout",
                        "message": f"no progress for {idle:g} seconds; the request was cancelled",
                    },
                    event="error",
                )
                yield frame("[DONE]")
                return
            if item[0] == "token":
                emitted += 1
                if item[2]:
                    chunk_choice = {
                        "index": 0,
                        "text": item[2],
                        "finish_reason": None,
                        "token_id": item[1],
                    }
                    if kind == "chat.completion":
                        chunk_choice = _chat_choice(chunk_choice, streaming=True)
                    yield frame(
                        {
                            "id": req_id,
                            "object": (
                                "chat.completion.chunk"
                                if kind == "chat.completion"
                                else kind
                            ),
                            "created": created,
                            "model": model_id,
                            "choices": [chunk_choice],
                        }
                    )
                continue
            _, reason, tail, error = item
            stream.finished = True
            if reason is FinishReason.FAILED:
                service.record_http("partial_stream" if emitted else "engine_error")
                yield frame(
                    {"type": "engine_error", "message": error or "generation failed"},
                    event="error",
                )
            else:
                service.record_http("ok")
                final_choice = {
                    "index": 0,
                    "text": tail,
                    "finish_reason": FINISH_REASONS[reason],
                }
                if kind == "chat.completion":
                    final_choice = _chat_choice(final_choice, streaming=True)
                yield frame(
                    {
                        "id": req_id,
                        "object": (
                            "chat.completion.chunk"
                            if kind == "chat.completion"
                            else kind
                        ),
                        "created": created,
                        "model": model_id,
                        "choices": [final_choice],
                    }
                )
            yield frame("[DONE]")
            return

    @app.post("/v1/chat/completions")
    async def chat(body: ChatCompletionRequest, request: Request):
        current = runtime()
        tokenizer = current.bundle.tokenizer.tokenizer
        if not getattr(tokenizer, "chat_template", None):
            raise ApiError(
                501,
                "chat_template_unavailable",
                "this tokenizer ships no chat template",
            )
        messages = [{"role": m.role, "content": m.content} for m in body.messages]
        if (
            not any(message["role"] == "system" for message in messages)
            and settings.system_prompt
        ):
            messages.insert(0, {"role": "system", "content": settings.system_prompt})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if body.continue_text:
            text += body.continue_text
        return await _respond(request, body, text, "chat.completion")

    @app.post("/v1/chat/end")
    async def chat_end(body: ChatEndRequest):
        """Stop every request of one chat. Other chats are not touched."""
        req_ids = active_chats.pop(body.chat_id, set())
        current = state["runtime"]
        cancelled = 0
        if current is not None:
            for req_id in req_ids:
                if await current.cancel(req_id):
                    cancelled += 1
        return {"chat_id": body.chat_id, "cancelled": cancelled}

    return app
