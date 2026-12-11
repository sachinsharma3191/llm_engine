import dataclasses

"""The observability links endpoint reports where each tool is, and null where none is deployed."""

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import make_builder, settings, wait_until_ready


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("links_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def _client(tokenizer, **urls):
    cfg = dataclasses.replace(settings(), **urls)
    return TestClient(create_app(cfg, builder=make_builder(tokenizer)))


def test_links_report_each_configured_tool(tokenizer):
    with _client(tokenizer, 
        prometheus_url="http://localhost:9090",
        grafana_url="http://localhost:3002",
        langfuse_url="http://localhost:3001",
        jaeger_url="http://localhost:16686",
    ) as client:
        wait_until_ready(client)
        body = client.get("/v1/observability/links").json()
    assert body == {
        "prometheus": "http://localhost:9090",
        "grafana": "http://localhost:3002",
        "langfuse": "http://localhost:3001",
        "jaeger": "http://localhost:16686",
        "metrics": "/metrics",
        "reports": "/v1/reports",
    }


def test_a_tool_that_is_not_deployed_is_null(tokenizer):
    with _client(tokenizer) as client:
        wait_until_ready(client)
        body = client.get("/v1/observability/links").json()
    assert body["prometheus"] is None and body["grafana"] is None and body["langfuse"] is None
    assert body["jaeger"] is None
    assert body["metrics"] == "/metrics"


def test_urls_come_from_environment(monkeypatch):
    from custom_lllm_infereence_engine.serving.settings import ServingSettings

    monkeypatch.setenv("ENGINE_GRAFANA_URL", "http://grafana.example:3000")
    assert ServingSettings.from_env().grafana_url == "http://grafana.example:3000"
