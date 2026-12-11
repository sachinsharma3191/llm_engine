"""Admin load-test API: auth, validation, busy handling and a real run over HTTP."""

import dataclasses
import json
import time

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.performance_toolkit import loadtest
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import ServerThread, make_builder, settings, wait_until_ready

TOKEN = "test-admin-token"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("lt_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def _client(tokenizer, tmp_path, target="http://127.0.0.1:9"):
    cfg = dataclasses.replace(
        settings(), admin_token=TOKEN, reports_dir=str(tmp_path / "reports"), loadtest_target=target
    )
    return TestClient(create_app(cfg, builder=make_builder(tokenizer)))


def _auth():
    return {"x-admin-token": TOKEN}


def _wait_done(client, run_id, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/admin/loadtests/{run_id}", headers=_auth()).json()
        if body["state"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("load test did not finish")


def test_the_admin_token_is_required(tokenizer, tmp_path):
    with _client(tokenizer, tmp_path) as client:
        assert client.post("/admin/loadtests", json={"requests": 1}).status_code == 401
        assert client.get("/admin/loadtests").status_code == 401


def test_a_bad_spec_is_refused_with_a_reason(tokenizer, tmp_path):
    with _client(tokenizer, tmp_path) as client:
        response = client.post("/admin/loadtests", json={"requests": 0}, headers=_auth())
        assert response.status_code == 422
        assert "requests must be between" in response.json()["error"]["message"]


def test_a_body_that_is_not_an_object_is_refused(tokenizer, tmp_path):
    with _client(tokenizer, tmp_path) as client:
        response = client.post("/admin/loadtests", json=[1, 2], headers=_auth())
        assert response.status_code == 400


def test_an_unreachable_target_is_recorded_as_a_failed_run(tokenizer, tmp_path):
    with _client(tokenizer, tmp_path, target="http://127.0.0.1:9") as client:
        started = client.post("/admin/loadtests", json={"requests": 1, "name": "down"}, headers=_auth())
        assert started.status_code == 202
        status = _wait_done(client, started.json()["id"])
        assert status["state"] == "failed"
        assert status["error"]


def test_a_real_load_test_runs_over_http_and_is_reported(tokenizer, tmp_path):
    import httpx

    from tests.integration.test_serving_api import free_port

    port = free_port()
    cfg = dataclasses.replace(
        settings(),
        admin_token=TOKEN,
        reports_dir=str(tmp_path / "reports"),
        loadtest_target=f"http://127.0.0.1:{port}",
    )
    server = ServerThread(create_app(cfg, builder=make_builder(tokenizer)), port=port)
    try:
        with httpx.Client(base_url=server.base, timeout=60) as http:
            deadline = time.monotonic() + 30
            while http.get("/health/ready").status_code != 200 and time.monotonic() < deadline:
                time.sleep(0.05)
            body = {"name": "e2e", "requests": 3, "concurrency": 2, "max_tokens": 4}
            started = http.post("/admin/loadtests", json=body, headers=_auth())
            assert started.status_code == 202
            run_id = started.json()["id"]
            status = {}
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                status = http.get(f"/admin/loadtests/{run_id}", headers=_auth()).json()
                if status["state"] in ("completed", "failed"):
                    break
                time.sleep(0.1)
            assert status["state"] == "completed", status
            report = status["report"]
            assert report["result"]["outcomes"]["completed"] == 3
            assert report["result"]["throughput"]["generated_tokens_per_s"] > 0
            summary = http.get(f"/admin/loadtests/{run_id}/summary", headers=_auth())
            assert summary.status_code == 200 and "# Load test: e2e" in summary.text
    finally:
        server.stop()


def test_the_cli_writes_the_same_report_against_a_live_server(tokenizer, tmp_path):
    cfg = dataclasses.replace(settings(), admin_token=TOKEN)
    server = ServerThread(create_app(cfg, builder=make_builder(tokenizer)))
    try:
        with TestClient(create_app(cfg, builder=make_builder(tokenizer))) as warm:
            wait_until_ready(warm)
        out = tmp_path / "cli-run"
        code = loadtest.main(
            ["--url", server.base, "--requests", "2", "--concurrency", "2", "--max-tokens", "4", "--output", str(out)]
        )
        assert code == 0
        data = json.loads((out / "loadtest.json").read_text())
        assert data["result"]["outcomes"]["completed"] == 2
        assert (out / "summary.md").read_text().startswith("# Load test:")
    finally:
        server.stop()
