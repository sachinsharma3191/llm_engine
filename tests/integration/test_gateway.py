"""Gateway in front of a real model service over HTTP: forwarding, streaming, admin and failure."""

import socket
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.gateway import create_gateway
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import (
    ServerThread,
    make_builder,
    settings,
    wait_until_ready,
)

TOKEN = "gateway-admin-token"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return TokenizerManager(
        TokenizerConfig(
            str(write_byte_tokenizer(tmp_path_factory.mktemp("gw_tok"))),
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def model_service(tokenizer):
    app = create_app(settings(admin_token=TOKEN), builder=make_builder(tokenizer))
    server = ServerThread(app)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if httpx.get(f"{server.base}/health/ready").status_code == 200:
            break
        time.sleep(0.1)
    yield server
    server.stop()


@pytest.fixture
def gateway(model_service):
    with TestClient(create_gateway(model_service.base)) as client:
        yield client



@pytest.fixture(autouse=True)
def no_network_downloads(monkeypatch):
    """A switch to an uncached model downloads first; stub it so tests never reach the Hub."""
    from custom_lllm_infereence_engine.serving import models as models_module

    monkeypatch.setattr(models_module, "snapshot_download", lambda **kwargs: "/stubbed")

class TestForwarding:

    def test_completion_through_the_gateway_matches_the_model_service(
        self, gateway, model_service
    ):
        body = {"prompt": "through the gateway", "max_tokens": 4, "seed": 2}
        direct = httpx.post(
            f"{model_service.base}/v1/completions", json=body, timeout=60
        ).json()
        relayed = gateway.post("/v1/completions", json=body).json()
        assert relayed["choices"][0]["token_ids"] == direct["choices"][0]["token_ids"]

    def test_streamed_completion_is_relayed_in_order(self, gateway):
        with gateway.stream(
            "POST",
            "/v1/completions",
            json={"prompt": "stream me", "max_tokens": 5, "stream": True},
        ) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            frames = [
                line[6:] for line in response.iter_lines() if line.startswith("data: ")
            ]
        assert frames[-1] == "[DONE]"
        assert any('"finish_reason": "length"' in frame for frame in frames)

    def test_model_service_errors_keep_their_status_and_shape(self, gateway):
        response = gateway.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "x"}]},
        )
        assert response.status_code == 501
        assert response.json()["error"]["type"] == "chat_template_unavailable"

    def test_catalog_and_models_are_relayed(self, gateway):
        assert gateway.get("/v1/models").json()["data"][0]["id"] == "tiny/model"
        assert "models" in gateway.get("/v1/catalog").json()

    def test_readiness_reports_the_model_service(self, gateway):
        ready = gateway.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["ready"] is True


class TestAdminThroughTheGateway:

    def test_the_admin_token_is_forwarded_and_a_load_switches_the_model(self, gateway):
        assert (
            gateway.post(
                "/admin/models/load", json={"model_id": "other/model"}
            ).status_code
            == 401
        )
        job_id = gateway.post(
            "/admin/models/load",
            json={"model_id": "other/model"},
            headers={"x-admin-token": TOKEN},
        ).json()["job_id"]
        deadline = time.monotonic() + 30
        status = None
        while time.monotonic() < deadline:
            status = gateway.get(f"/admin/models/jobs/{job_id}").json()["status"]
            if status != "running":
                break
            time.sleep(0.05)
        assert status == "done"
        assert gateway.get("/v1/catalog").json()["active"] == "other/model"
        gateway.post(
            "/admin/models/load",
            json={"model_id": "tiny/model"},
            headers={"x-admin-token": TOKEN},
        )


class TestFailure:

    def test_an_unreachable_model_service_is_reported_as_unavailable(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]
        with TestClient(create_gateway(f"http://127.0.0.1:{dead_port}")) as client:
            ready = client.get("/health/ready")
            assert ready.status_code == 503 and ready.json()["reasons"] == [
                "model service unreachable"
            ]
            completion = client.post("/v1/completions", json={"prompt": "x"})
            assert completion.status_code == 502
            assert completion.json()["error"]["type"] == "unavailable"
            assert client.get("/health/live").json()["live"] is True
