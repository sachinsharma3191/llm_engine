"""Gateway: the public HTTP entry point. Holds no model; forwards to the model service.

UI -> gateway -> model service. Streams are relayed chunk by chunk, so a token
reaches the browser as soon as the model service emits it. When the browser
disconnects, the upstream connection closes, and the model service cancels that
request and frees its KV blocks.

The gateway counts what it relays (requests by route and status class, upstream
latency, upstream failures) and, when a reports directory is set, appends a sample
of those counters to its own history file. Reports and history are forwarded to
the model service, so one address serves the whole stack.
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from custom_lllm_infereence_engine.observability.metrics import Registry
from custom_lllm_infereence_engine.gateway.sse import SseObserver
from custom_lllm_infereence_engine.observability.recorder import (
    MAX_READ_LIMIT,
    HistoryRecorder,
)

UNREACHABLE = {
    "error": {"type": "unavailable", "message": "the model service is unreachable"}
}
FORWARDED_HEADERS = ("content-type", "x-admin-token", "accept")
UPSTREAM_BUCKETS = (0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
HISTORY_LAYERS = ("backend", "gateway")
# Only inference responses enter the client-facing SLI. Health, admin, model and report
# traffic is not user-visible inference, and chat/end is a control action.
CLIENT_SLI_ROUTES = frozenset({"completions", "chat"})
BAD_REASONS = frozenset(
    {
        "overloaded",
        "breaker_open",
        "draining",
        "engine_error",
        "timeout",
        "partial_stream",
        "switching_model",
        "upstream_unreachable",
        "upstream_stream_failed",
    }
)


def classify_status(status: int, body: bytes) -> tuple[str, str]:
    """Client-facing (sli, reason) for a complete, non-streamed response."""
    if 200 <= status < 300:
        return "good", "ok"
    if status in (401, 403) or 400 <= status < 500 and status != 429:
        return "excluded", "invalid"
    if status == 429:
        return "bad", "overloaded"
    reason = None
    try:
        reason = json.loads(body)["error"]["type"]
    except (ValueError, KeyError, TypeError):
        pass
    if reason not in BAD_REASONS:
        reason = "timeout" if status == 504 else "engine_error"
    return "bad", reason

logger = logging.getLogger(__name__)


def route_of(path: str) -> str:
    """Map a request path to a fixed route label. Unknown paths share one label."""
    if path.startswith("/health"):
        return "health"
    if path.startswith("/admin"):
        return "admin"
    if path.startswith("/v1/reports"):
        return "reports"
    if path.startswith("/v1/history"):
        return "history"
    for prefix, name in (
        ("/v1/chat/completions", "chat"),
        ("/v1/chat/end", "chat_end"),
        ("/v1/completions", "completions"),
        ("/v1/models", "models"),
        ("/v1/catalog", "catalog"),
        ("/v1/status", "status"),
        ("/metrics", "metrics"),
    ):
        if path.startswith(prefix):
            return name
    return "other"


def _relay_headers(request: Request) -> dict[str, str]:
    return {
        name: request.headers[name]
        for name in FORWARDED_HEADERS
        if name in request.headers
    }


def create_gateway(
    upstream: str,
    *,
    timeout_seconds: float = 600.0,
    reports_dir: str | None = None,
    sample_seconds: float = 0.0,
) -> FastAPI:
    if sample_seconds < 0:
        raise ValueError("sample_seconds must not be negative")
    client = httpx.AsyncClient(
        base_url=upstream.rstrip("/"),
        timeout=httpx.Timeout(connect=5.0, read=timeout_seconds, write=60.0, pool=5.0),
    )
    registry = Registry()
    requests_total = registry.counter(
        "gateway_requests_total",
        "Upstream calls relayed, by route and response class",
        ("route", "status_class"),
    )
    upstream_seconds = registry.histogram(
        "gateway_upstream_seconds",
        "Time from forwarding a request to the upstream response headers",
        UPSTREAM_BUCKETS,
        ("route",),
    )
    upstream_errors = registry.counter(
        "gateway_upstream_errors_total",
        "Upstream calls that failed to connect or answered with no response",
        ("route",),
    )
    # Client-visible failures the gateway itself produced. Responses the model service
    # answered are counted there, so these events never overlap with the engine's counts.
    client_outcomes = registry.counter(
        "gateway_client_outcomes_total",
        "Client-visible failures the gateway produced itself, by SLI class and reason",
        ("sli", "reason"),
    )
    recorder = HistoryRecorder(reports_dir, "gateway") if reports_dir else None

    def _by_sli(sli: str) -> float:
        return sum(v for key, v in client_outcomes.samples.items() if key[0] == sli)

    def gateway_sample(now: float) -> dict:
        """Cumulative counters for one history line. The UI turns them into rates."""
        by_class: dict[str, float] = {}
        for key, value in requests_total.samples.items():
            by_class[key[1]] = by_class.get(key[1], 0.0) + value
        calls = sum(row[-1] for row in upstream_seconds.counts.values())
        return {
            "t": now,
            "layer": "gateway",
            "requests": int(sum(by_class.values())),
            "2xx": int(by_class.get("2xx", 0)),
            "4xx": int(by_class.get("4xx", 0)),
            "5xx": int(by_class.get("5xx", 0)),
            "upstream_calls": int(calls),
            "upstream_seconds": sum(upstream_seconds.sums.values()),
            "upstream_errors": int(sum(upstream_errors.samples.values())),
            **{f"client_{sli}": int(_by_sli(sli)) for sli in ("good", "bad", "excluded")},
        }

    async def sample_forever() -> None:
        while True:
            await asyncio.sleep(sample_seconds)
            try:
                record = gateway_sample(time.time())
                await asyncio.to_thread(recorder.append, record)
            except Exception as exc:  # noqa: BLE001 - a missed sample must not stop the sampler
                logger.warning("gateway history sample skipped: %s", exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        sampler = None
        if recorder is not None and sample_seconds > 0:
            sampler = asyncio.create_task(sample_forever())
        yield
        if sampler is not None:
            sampler.cancel()
        await client.aclose()

    app = FastAPI(title="engine-gateway", lifespan=lifespan)

    def count_client(route: str, sli: str, reason: str) -> None:
        if route in CLIENT_SLI_ROUTES:
            client_outcomes.inc(sli=sli, reason=reason)

    def count_response(route: str, status_code: int) -> None:
        requests_total.inc(route=route, status_class=f"{status_code // 100}xx")

    async def send_json(
        method: str, path: str, request: Request | None = None
    ) -> Response:
        route = route_of(path)
        headers = _relay_headers(request) if request is not None else {}
        body = await request.body() if request is not None and method != "GET" else None
        started = time.perf_counter()
        try:
            upstream_response = await client.request(
                method, path, headers=headers, content=body
            )
        except httpx.HTTPError:
            upstream_errors.inc(route=route)
            count_client(route, "bad", "upstream_unreachable")
            count_response(route, 502)
            return JSONResponse(UNREACHABLE, status_code=502)
        upstream_seconds.observe(time.perf_counter() - started, route=route)
        count_response(route, upstream_response.status_code)
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get(
                "content-type", "application/json"
            ),
        )

    async def relay_stream(request: Request, path: str) -> Response:
        route = route_of(path)
        body = await request.body()
        started = time.perf_counter()
        try:
            upstream_request = client.build_request(
                "POST", path, headers=_relay_headers(request), content=body
            )
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError:
            upstream_errors.inc(route=route)
            count_client(route, "bad", "upstream_unreachable")
            count_response(route, 502)
            return JSONResponse(UNREACHABLE, status_code=502)
        upstream_seconds.observe(time.perf_counter() - started, route=route)
        count_response(route, upstream_response.status_code)
        content_type = upstream_response.headers.get("content-type", "application/json")
        if not content_type.startswith("text/event-stream"):
            data = await upstream_response.aread()
            await upstream_response.aclose()
            sli, reason = classify_status(upstream_response.status_code, data)
            count_client(route, sli, reason)
            return Response(
                content=data,
                status_code=upstream_response.status_code,
                media_type=content_type,
            )

        async def relay():
            # One client-facing outcome per stream, decided when the stream ends:
            #   complete ([DONE] and no error event)        -> good
            #   error event then [DONE]                      -> bad, partial_stream
            #   ended or failed without [DONE]               -> bad, upstream_stream_failed
            #   client went away before the end              -> excluded, client_cancelled
            observer = SseObserver()
            outcome: tuple[str, str] | None = None
            try:
                async for chunk in upstream_response.aiter_raw():
                    observer.feed(chunk)
                    yield chunk
                if observer.done and not observer.error_seen:
                    outcome = ("good", "ok")
                elif observer.done:
                    outcome = ("bad", "partial_stream")
                else:
                    outcome = ("bad", "upstream_stream_failed")
            except httpx.HTTPError:
                outcome = ("bad", "upstream_stream_failed")
            finally:
                sli, reason = outcome if outcome is not None else ("excluded", "client_cancelled")
                count_client(route, sli, reason)
                await upstream_response.aclose()

        return StreamingResponse(
            relay(),
            status_code=upstream_response.status_code,
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    @app.get("/health/live")
    async def live():
        return {"live": True, "role": "gateway"}

    @app.get("/health/ready")
    async def ready():
        response = await send_json("GET", "/health/ready")
        if response.status_code == 502:
            return JSONResponse(
                {
                    "ready": False,
                    "reasons": ["model service unreachable"],
                    "role": "gateway",
                },
                status_code=503,
            )
        return response

    @app.get("/v1/models")
    async def models():
        return await send_json("GET", "/v1/models")

    @app.get("/v1/catalog")
    async def catalog():
        return await send_json("GET", "/v1/catalog")

    @app.get("/v1/status")
    async def status():
        return await send_json("GET", "/v1/status")

    @app.get("/metrics")
    async def metrics():
        return await send_json("GET", "/metrics")

    @app.get("/gateway/metrics")
    async def gateway_metrics():
        # The gateway's own registry: client-facing outcomes. Kept apart from /metrics,
        # which is proxied from the model service and must stay the backend's signal.
        return PlainTextResponse(registry.render())

    @app.get("/v1/reports")
    async def reports_index():
        return await send_json("GET", "/v1/reports")

    @app.get("/v1/reports/{name}")
    async def report(name: str):
        return await send_json("GET", f"/v1/reports/{name}")

    @app.get("/v1/history/{layer}")
    async def history(layer: str, limit: int = Query(720, ge=1, le=MAX_READ_LIMIT)):
        if layer not in HISTORY_LAYERS:
            return JSONResponse(
                {"error": {"type": "not_found", "message": f"no history for layer {layer!r}"}},
                status_code=404,
            )
        if layer == "gateway":
            if recorder is None:
                return {"layer": layer, "enabled": False, "samples": []}
            rows = await asyncio.to_thread(recorder.read_last, limit)
            return {"layer": layer, "enabled": True, "samples": rows}
        return await send_json("GET", f"/v1/history/{layer}?limit={limit}")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await relay_stream(request, "/v1/completions")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await relay_stream(request, "/v1/chat/completions")

    @app.post("/v1/chat/end")
    async def chat_end(request: Request):
        return await relay_stream(request, "/v1/chat/end")

    @app.post("/admin/models/{action}")
    async def admin_models(action: str, request: Request):
        return await send_json("POST", f"/admin/models/{action}", request)

    @app.get("/admin/models/jobs/{job_id}")
    async def admin_job(job_id: str):
        return await send_json("GET", f"/admin/models/jobs/{job_id}")

    @app.post("/admin/{action}")
    async def admin(action: str, request: Request):
        return await send_json("POST", f"/admin/{action}", request)

    app.state.gateway_sample = gateway_sample
    app.state.gateway_recorder = recorder
    return app
