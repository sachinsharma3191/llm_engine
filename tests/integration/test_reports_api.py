"""Reports contract: each report endpoint answers from live metrics, unknown names are refused.

Uses the same tiny seeded model and builder as the serving tests.
"""

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.observability.reports import BUILDERS, REPORT_NAMES
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import PROMPT, make_builder, settings, wait_until_ready


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("reports_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture
def client(tokenizer):
    app = create_app(settings(), builder=make_builder(tokenizer))
    with TestClient(app) as test_client:
        wait_until_ready(test_client)
        yield test_client


def test_the_index_lists_every_report(client):
    body = client.get("/v1/reports").json()
    assert body["reports"] == list(REPORT_NAMES)


def test_an_unknown_report_is_a_404_in_the_standard_error_shape(client):
    response = client.get("/v1/reports/not-a-metric")
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "not_found"


@pytest.mark.parametrize("name", REPORT_NAMES)
def test_each_report_answers_with_its_name_model_and_timestamp(client, name):
    response = client.get(f"/v1/reports/{name}")
    assert response.status_code == 200
    body = response.json()
    assert body["report"] == name
    assert body["model"] == "tiny/model"
    assert isinstance(body["sampled_at"], float)


def test_reports_reflect_a_completed_request(client):
    assert client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 3}).status_code == 200

    requests = client.get("/v1/reports/requests").json()
    assert requests["outcomes"]["completed"] == 1
    assert requests["finished"] == 1
    assert requests["completed_share"] == 1.0

    latency = client.get("/v1/reports/latency").json()
    assert latency["overall"]["count"] == 1
    assert latency["by_outcome"]["completed"]["count"] == 1
    assert latency["by_outcome"]["failed"]["count"] == 0

    assert client.get("/v1/reports/ttft").json()["count"] == 1
    assert client.get("/v1/reports/tpot").json()["count"] >= 0

    throughput = client.get("/v1/reports/throughput").json()
    assert throughput["tokens_total"] >= 1
    assert throughput["admitted"] >= 1


def test_slo_accounting_sees_the_completion(client):
    client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
    slo = client.get("/v1/reports/slo").json()
    assert slo["eligible"] == 1
    assert slo["unavailable"] == 0
    assert slo["availability"] == 1.0
    assert slo["availability_target"] == 0.99


def test_breaker_and_capacity_reports_are_consistent(client):
    breaker = client.get("/v1/reports/breaker").json()
    assert breaker["state"] == "closed"
    assert set(breaker["transitions"]) == {"closed", "open", "half_open"}

    capacity = client.get("/v1/reports/capacity").json()
    kv = capacity["kv"]
    assert kv["total"] >= kv["active"] + kv["cached"]
    assert capacity["queue_depth"] == 0


def test_overview_carries_headline_numbers_and_insights(client):
    client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
    overview = client.get("/v1/reports/overview").json()
    assert overview["headline"]["requests_finished"] == 1
    assert overview["headline"]["breaker"] == "closed"
    assert overview["headline"]["availability"] == 1.0
    titles = [item["title"] for item in overview["insights"]]
    assert "No problems detected" in titles
    assert all(item["severity"] in {"ok", "info", "warning", "critical"} for item in overview["insights"])


def test_every_report_name_has_a_builder_or_is_overview():
    assert set(REPORT_NAMES) == {"overview", *BUILDERS}


def test_reports_are_refused_while_the_model_is_switching(client):
    client.app.state.engine["switching"] = True
    try:
        response = client.get("/v1/reports/requests")
        assert response.status_code == 503
        assert response.json()["error"]["type"] == "switching_model"
    finally:
        client.app.state.engine["switching"] = False
