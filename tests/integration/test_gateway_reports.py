"""Gateway reports: pass-through to the model service, its own history, and its relay counters."""

import time

import httpx
import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.gateway import create_gateway
from custom_lllm_infereence_engine.gateway.app import route_of
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import (
    PROMPT,
    ServerThread,
    make_builder,
    settings,
    wait_until_ready,
)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return TokenizerManager(
        TokenizerConfig(
            str(write_byte_tokenizer(tmp_path_factory.mktemp("gw_reports_tok"))),
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def model_service(tokenizer):
    app = create_app(settings(), builder=make_builder(tokenizer))
    server = ServerThread(app)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if httpx.get(f"{server.base}/health/ready").status_code == 200:
            break
        time.sleep(0.1)
    yield server
    server.stop()


@pytest.fixture
def gateway(model_service, tmp_path):
    app = create_gateway(model_service.base, reports_dir=str(tmp_path), sample_seconds=0.0)
    with TestClient(app) as client:
        yield client


def test_reports_are_forwarded_to_the_model_service(gateway):
    assert gateway.get("/v1/reports").json()["reports"][0] == "overview"
    body = gateway.get("/v1/reports/requests").json()
    assert body["report"] == "requests"
    assert gateway.get("/v1/reports/not-a-metric").status_code == 404


def test_gateway_history_samples_its_relay_counters(gateway):
    assert gateway.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2}).status_code == 200
    assert gateway.get("/v1/models").status_code == 200

    gateway.app.state.gateway_recorder.append(gateway.app.state.gateway_sample(time.time()))
    body = gateway.get("/v1/history/gateway").json()
    assert body["enabled"] is True
    sample = body["samples"][-1]
    assert sample["layer"] == "gateway"
    assert sample["requests"] >= 2
    assert sample["2xx"] >= 2
    assert sample["upstream_calls"] >= 2
    assert sample["upstream_errors"] == 0


def test_backend_history_is_forwarded_and_disabled_there(gateway):
    body = gateway.get("/v1/history/backend").json()
    assert body == {"layer": "backend", "enabled": False, "samples": []}


def test_unknown_history_layers_are_refused_locally(gateway):
    response = gateway.get("/v1/history/elsewhere")
    assert response.status_code == 404


def test_gateway_without_a_directory_reports_history_disabled(model_service):
    with TestClient(create_gateway(model_service.base)) as client:
        assert client.get("/v1/history/gateway").json() == {"layer": "gateway", "enabled": False, "samples": []}


def test_unreachable_upstream_is_counted_as_an_upstream_error(tmp_path):
    dead = create_gateway("http://127.0.0.1:9", reports_dir=str(tmp_path))
    with TestClient(dead) as client:
        assert client.get("/v1/models").status_code == 502
        sample = client.app.state.gateway_sample(time.time())
        assert sample["upstream_errors"] == 1
        assert sample["5xx"] == 1


@pytest.mark.parametrize(
    ("path", "route"),
    [
        ("/v1/completions", "completions"),
        ("/v1/chat/completions", "chat"),
        ("/v1/chat/end", "chat_end"),
        ("/v1/reports/slo", "reports"),
        ("/v1/history/gateway", "history"),
        ("/admin/drain", "admin"),
        ("/health/ready", "health"),
        ("/something/else", "other"),
    ],
)
def test_paths_map_to_fixed_route_labels(path, route):
    assert route_of(path) == route
