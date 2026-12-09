"""Gateway-owned client failures: counted once, only when the gateway produced the failure.

A stub model service stands in for the engine so each stream failure happens on a real
HTTP connection, with headers already sent.
"""

import asyncio
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.gateway import create_gateway
from tests.integration.test_serving_api import ServerThread


def _frame(text: str) -> bytes:
    return f'data: {{"choices":[{{"text":"{text}"}}]}}\n\n'.encode()


def _stub_service() -> FastAPI:
    """One completion route; the prompt selects the scenario, as the gateway forwards a fixed path."""
    app = FastAPI()

    @app.post("/v1/completions")
    async def complete(request: Request):
        scenario = (await request.json())["prompt"]
        if scenario == "refused":
            return JSONResponse(
                {"error": {"type": "breaker_open", "message": "engine breaker is open"}},
                status_code=503,
            )

        async def body():
            yield _frame("a")
            if scenario == "cut":
                await asyncio.sleep(0.05)
                raise ConnectionError("engine process died mid-stream")
            if scenario == "ended-early":
                return
            yield _frame("b")
            yield b"data: [DONE]\n\n"

        return StreamingResponse(body(), media_type="text/event-stream")

    return app


@pytest.fixture(scope="module")
def stub():
    server = ServerThread(_stub_service())
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{server.base}/nothing").status_code in (404, 405):
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    yield server
    server.stop()


@pytest.fixture
def gateway(stub):
    with TestClient(create_gateway(stub.base)) as client:
        yield client


def _owned_bad(client) -> int:
    return client.app.state.gateway_sample(time.time())["owned_bad"]


def test_a_complete_stream_is_not_a_gateway_failure(gateway):
    response = gateway.post("/v1/completions", json={"prompt": "complete"})
    assert b"[DONE]" in response.content
    assert _owned_bad(gateway) == 0


def test_a_stream_cut_after_headers_is_one_gateway_failure(gateway):
    response = gateway.post("/v1/completions", json={"prompt": "cut"})
    # The client receives a truncated stream: the first frame, then no [DONE].
    assert b"[DONE]" not in response.content
    assert _owned_bad(gateway) == 1


def test_a_stream_that_ends_without_done_is_one_gateway_failure(gateway):
    response = gateway.post("/v1/completions", json={"prompt": "ended-early"})
    assert b"[DONE]" not in response.content
    assert _owned_bad(gateway) == 1


def test_an_engine_refusal_is_left_to_the_engine_that_counted_it(gateway):
    # 503 from the breaker is the engine's own response. The gateway relays it and does not count it again.
    response = gateway.post("/v1/completions", json={"prompt": "refused"})
    assert response.status_code == 503
    assert _owned_bad(gateway) == 0


def test_repeated_failures_accumulate_without_resetting(gateway):
    for _ in range(3):
        gateway.post("/v1/completions", json={"prompt": "cut"})
    assert _owned_bad(gateway) == 3
