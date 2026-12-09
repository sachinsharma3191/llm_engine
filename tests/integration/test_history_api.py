"""Backend history: the sampler's line reaches the history endpoint, and an absent directory is reported as disabled."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import PROMPT, make_builder, settings, wait_until_ready


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("history_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def _client(tokenizer, **overrides):
    app = create_app(settings(**overrides), builder=make_builder(tokenizer))
    return TestClient(app)


def test_a_sample_is_written_and_served_back(tokenizer, tmp_path):
    with _client(tokenizer, reports_dir=str(tmp_path)) as client:
        wait_until_ready(client)
        assert client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 3}).status_code == 200

        record = asyncio.run(client.app.state.engine["sample_now"]())
        assert record is not None
        assert record["layer"] == "backend"
        assert record["model"] == "tiny/model"
        assert record["finished"] == 1
        assert record["tokens"] >= 1

        body = client.get("/v1/history/backend").json()
        assert body["enabled"] is True
        assert body["layer"] == "backend"
        assert body["samples"][-1]["tokens"] == record["tokens"]
        assert (tmp_path / "backend.jsonl").exists()


def test_history_is_reported_disabled_without_a_directory(tokenizer):
    with _client(tokenizer) as client:
        wait_until_ready(client)
        assert client.get("/v1/history/backend").json() == {"layer": "backend", "enabled": False, "samples": []}


def test_only_the_backend_layer_has_backend_history(tokenizer, tmp_path):
    with _client(tokenizer, reports_dir=str(tmp_path)) as client:
        wait_until_ready(client)
        response = client.get("/v1/history/gateway")
        assert response.status_code == 404
        assert response.json()["error"]["type"] == "not_found"


def test_the_history_limit_is_bounded(tokenizer, tmp_path):
    with _client(tokenizer, reports_dir=str(tmp_path)) as client:
        wait_until_ready(client)
        assert client.get("/v1/history/backend?limit=0").status_code == 400
        assert client.get("/v1/history/backend?limit=99999").status_code == 400
        assert client.get("/v1/history/backend?limit=5").status_code == 200


def test_no_sample_is_taken_while_the_model_is_switching(tokenizer, tmp_path):
    with _client(tokenizer, reports_dir=str(tmp_path)) as client:
        wait_until_ready(client)
        client.app.state.engine["switching"] = True
        try:
            assert asyncio.run(client.app.state.engine["sample_now"]()) is None
        finally:
            client.app.state.engine["switching"] = False
