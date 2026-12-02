"""End to end on the real HTTP stack: ready -> generate -> stream -> cancel -> drain -> shutdown."""

import time

import httpx

from tests.e2e.conftest import ADMIN_TOKEN, Backend


def test_ready_models_and_a_completion(backend):
    ready = backend.wait_until("/health/ready", 200).json()
    assert (
        ready["ready"] is True
        and ready["device"] == "cpu"
        and ready["dtype"] == "float32"
    )
    with backend.client() as http:
        models = http.get("/v1/models").json()["data"]
        assert models[0]["id"] == "tiny-harness"
        body = http.post(
            "/v1/completions", json={"prompt": "end to end", "max_tokens": 5, "seed": 3}
        ).json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "length"
    assert len(choice["token_ids"]) == 5


def test_streaming_matches_the_non_streaming_text(backend):
    payload = {"prompt": "stream check", "max_tokens": 6}
    with backend.client() as http:
        whole = http.post("/v1/completions", json=payload).json()["choices"][0]["text"]
        frames = []
        with http.stream(
            "POST", "/v1/completions", json={**payload, "stream": True}
        ) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    frames.append(line[6:])
    assert frames[-1] == "[DONE]"
    streamed = "".join(
        chunk["choices"][0]["text"]
        for chunk in (__import__("json").loads(f) for f in frames[:-1])
    )
    assert streamed == whole


def test_client_disconnect_cancels_and_is_counted(fresh_backend):
    with fresh_backend.client() as http:
        with http.stream(
            "POST",
            "/v1/completions",
            json={"prompt": "leave early", "max_tokens": 200, "stream": True},
        ) as held:
            lines = held.iter_lines()
            next(lines)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        text = httpx.get(f"{fresh_backend.base}/metrics").text
        if 'engine_requests_total{outcome="cancelled"} 1' in text:
            break
        time.sleep(0.2)
    assert 'engine_requests_total{outcome="cancelled"} 1' in text


def test_admin_drain_refuses_work_and_resume_restores_it(fresh_backend):
    admin = {"x-admin-token": ADMIN_TOKEN}
    with fresh_backend.client() as http:
        assert http.post("/admin/drain").status_code == 401
        assert (
            http.post("/admin/drain", headers={"x-admin-token": "wrong"}).status_code
            == 401
        )
        drained = http.post("/admin/drain", headers=admin)
        assert drained.status_code == 200 and drained.json()["state"] == "stopped"
        assert http.get("/health/ready").status_code == 503
        refused = http.post("/v1/completions", json={"prompt": "late", "max_tokens": 2})
        assert (
            refused.status_code == 503 and refused.json()["error"]["type"] == "draining"
        )
        assert http.post("/admin/resume", headers=admin).status_code == 200
        assert http.get("/health/ready").status_code == 200
        assert (
            http.post(
                "/v1/completions", json={"prompt": "back", "max_tokens": 2}
            ).status_code
            == 200
        )


def test_clean_shutdown_on_sigterm(fresh_backend):
    fresh_backend.assert_graceful_exit(fresh_backend.stop())


def test_admin_endpoints_are_disabled_without_a_configured_token():
    server = Backend(ENGINE_ADMIN_TOKEN="")
    try:
        server.wait_until("/health/ready", 200)
        with server.client() as http:
            assert http.post("/admin/drain").status_code == 404
    finally:
        server.stop()
