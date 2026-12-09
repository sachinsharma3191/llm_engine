"""Gateway client-facing outcomes: one terminal outcome per inference request.

A stub model service stands in for the engine so each stream ends in a chosen way over a
real HTTP connection. The prompt selects the scenario, because the gateway always
forwards to the same completion path.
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


DONE = b"data: [DONE]\n\n"
ERROR = b'event: error\ndata: {"type":"timeout","message":"no progress"}\n\n'


def _stub_service() -> FastAPI:
    app = FastAPI()

    @app.post("/v1/completions")
    async def complete(request: Request):
        scenario = (await request.json())["prompt"]
        if scenario == "refused":
            return JSONResponse(
                {"error": {"type": "breaker_open", "message": "engine breaker is open"}},
                status_code=503,
            )
        if scenario == "unavailable-json":
            return JSONResponse(
                {"error": {"type": "overloaded", "message": "too many concurrent requests"}},
                status_code=429,
            )

        async def body():
            if scenario == "complete":
                yield _frame("a")
                yield _frame("b")
                yield DONE
            elif scenario == "sentinel-text":
                # Generated text that spells the sentinel, then the stream is cut short.
                yield _frame("[DONE]")
            elif scenario == "split":
                for byte in _frame("a") + _frame("b") + DONE:
                    yield bytes([byte])
            elif scenario == "partial":
                # The model service's own mid-stream failure: an error event, then [DONE].
                yield _frame("a")
                yield ERROR
                yield DONE
            elif scenario == "cut":
                yield _frame("a")
                await asyncio.sleep(0.05)
                raise ConnectionError("engine process died mid-stream")
            elif scenario == "ended-early":
                yield _frame("a")
            elif scenario == "slow":
                yield _frame("a")
                await asyncio.sleep(1.5)
                yield _frame("b")
                yield DONE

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


def _counts(client) -> dict:
    sample = client.app.state.gateway_sample(time.time())
    return {k: sample[k] for k in ("client_good", "client_bad", "client_excluded")}


def _post(client, prompt: str):
    return client.post("/v1/completions", json={"prompt": prompt})


def test_a_complete_stream_is_one_good_outcome(gateway):
    response = _post(gateway, "complete")
    assert response.content.endswith(DONE)
    assert _counts(gateway) == {"client_good": 1, "client_bad": 0, "client_excluded": 0}


def test_generated_text_that_spells_the_sentinel_does_not_complete_a_stream(gateway):
    response = _post(gateway, "sentinel-text")
    assert b"[DONE]" in response.content  # the text itself is forwarded unchanged
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_a_terminal_event_split_across_network_chunks_is_still_a_good_outcome(gateway):
    response = _post(gateway, "split")
    assert response.content.endswith(DONE)
    assert _counts(gateway) == {"client_good": 1, "client_bad": 0, "client_excluded": 0}


def test_a_stream_that_ends_early_is_one_bad_outcome(gateway):
    response = _post(gateway, "ended-early")
    assert b"[DONE]" not in response.content
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_an_upstream_failure_after_headers_is_one_bad_outcome(gateway):
    response = _post(gateway, "cut")
    assert b"[DONE]" not in response.content
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_a_model_service_partial_stream_is_exactly_one_bad_client_event(gateway):
    response = _post(gateway, "partial")
    assert ERROR in response.content and response.content.endswith(DONE)
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_an_engine_refusal_is_one_bad_client_event(gateway):
    response = _post(gateway, "refused")
    assert response.status_code == 503
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_a_json_overload_is_one_bad_client_event(gateway):
    response = _post(gateway, "unavailable-json")
    assert response.status_code == 429
    assert _counts(gateway) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}


def test_repeated_failures_accumulate_without_resetting(gateway):
    for _ in range(3):
        _post(gateway, "cut")
    assert _counts(gateway)["client_bad"] == 3


def test_a_deliberate_disconnect_is_excluded_and_not_a_failure(stub):
    """A real socket: the client reads one frame and hangs up while the stream is still open."""
    app = create_gateway(stub.base)
    server = ServerThread(app)
    try:
        with httpx.stream(
            "POST",
            f"{server.base}/v1/completions",
            json={"prompt": "slow"},
            timeout=10,
        ) as response:
            for _ in response.iter_bytes():
                break
        deadline = time.monotonic() + 10
        counts = app.state.gateway_sample(time.time())
        while time.monotonic() < deadline and counts["client_excluded"] < 1:
            time.sleep(0.05)
            counts = app.state.gateway_sample(time.time())
        assert counts["client_excluded"] == 1
        assert counts["client_bad"] == 0
        assert counts["client_good"] == 0
    finally:
        server.stop()


def test_the_client_outcome_is_scrapeable_from_the_gateway_registry(gateway):
    _post(gateway, "partial")
    body = gateway.get("/gateway/metrics").text
    assert 'gateway_client_outcomes_total{sli="bad",reason="partial_stream"} 1' in body


def test_an_unreachable_model_service_is_one_bad_client_event():
    # Nothing listens on this port: the connection is refused before any response.
    with TestClient(create_gateway("http://127.0.0.1:9")) as client:
        response = client.post("/v1/completions", json={"prompt": "x"})
        assert response.status_code == 502
        assert _counts(client) == {"client_good": 0, "client_bad": 1, "client_excluded": 0}
        assert 'reason="upstream_unreachable"} 1' in client.get("/gateway/metrics").text
