"""Gateway: the public HTTP entry point. Holds no model; forwards to the model service.

UI -> gateway -> model service. Streams are relayed chunk by chunk, so a token
reaches the browser as soon as the model service emits it. When the browser
disconnects, the upstream connection closes, and the model service cancels that
request and frees its KV blocks.
"""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UNREACHABLE = {
    "error": {"type": "unavailable", "message": "the model service is unreachable"}
}
FORWARDED_HEADERS = ("content-type", "x-admin-token", "accept")


def _relay_headers(request: Request) -> dict[str, str]:
    return {
        name: request.headers[name]
        for name in FORWARDED_HEADERS
        if name in request.headers
    }


def create_gateway(upstream: str, *, timeout_seconds: float = 600.0) -> FastAPI:
    client = httpx.AsyncClient(
        base_url=upstream.rstrip("/"),
        timeout=httpx.Timeout(connect=5.0, read=timeout_seconds, write=60.0, pool=5.0),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await client.aclose()

    app = FastAPI(title="engine-gateway", lifespan=lifespan)

    async def send_json(
        method: str, path: str, request: Request | None = None
    ) -> Response:
        headers = _relay_headers(request) if request is not None else {}
        body = await request.body() if request is not None and method != "GET" else None
        try:
            upstream_response = await client.request(
                method, path, headers=headers, content=body
            )
        except httpx.HTTPError:
            return JSONResponse(UNREACHABLE, status_code=502)
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type=upstream_response.headers.get(
                "content-type", "application/json"
            ),
        )

    async def relay_stream(request: Request, path: str) -> Response:
        body = await request.body()
        try:
            upstream_request = client.build_request(
                "POST", path, headers=_relay_headers(request), content=body
            )
            upstream_response = await client.send(upstream_request, stream=True)
        except httpx.HTTPError:
            return JSONResponse(UNREACHABLE, status_code=502)
        content_type = upstream_response.headers.get("content-type", "application/json")
        if not content_type.startswith("text/event-stream"):
            data = await upstream_response.aread()
            await upstream_response.aclose()
            return Response(
                content=data,
                status_code=upstream_response.status_code,
                media_type=content_type,
            )

        async def relay():
            try:
                async for chunk in upstream_response.aiter_raw():
                    yield chunk
            finally:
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

    return app
