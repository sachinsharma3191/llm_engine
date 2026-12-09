"""Prompt-token counter: each request's prompt tokens are counted once, at its terminal event."""

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.serving import create_app
from tests.fixtures.tiny_lm import write_byte_tokenizer
from tests.integration.test_serving_api import PROMPT, make_builder, settings, wait_until_ready


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("prompt_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def test_prompt_tokens_are_counted_once_per_completed_request(tokenizer):
    expected = len(tokenizer.encode(PROMPT).input_ids)
    app = create_app(settings(), builder=make_builder(tokenizer))
    with TestClient(app) as client:
        wait_until_ready(client)
        assert client.get("/v1/reports/throughput").json()["prompt_tokens_total"] == 0

        assert client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2}).status_code == 200
        assert client.get("/v1/reports/throughput").json()["prompt_tokens_total"] == expected

        assert client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2}).status_code == 200
        assert client.get("/v1/reports/throughput").json()["prompt_tokens_total"] == 2 * expected
