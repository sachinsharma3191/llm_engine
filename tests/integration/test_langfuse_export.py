"""Request traces reach Langfuse with the right shape, and never slow or fail a request."""

import base64
import json
import threading

import httpx
import pytest
import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.scheduler import ContinuousBatchingScheduler
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.observability import Registry
from custom_lllm_infereence_engine.observability.tracing import LangfuseExporter
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer
from tests.integration.test_scheduler import BLOCK, FakeClock, request

PROMPT = "secret prompt text"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("lf_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def _service(tokenizer, sink, registry):
    model = build_tiny_model(seed=0)
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=next(model.parameters()).dtype, block_size=BLOCK
    )
    kv = KVCacheManager(spec, 128, device=torch.device("cpu"), model_key="tiny@rev0")
    scheduler = ContinuousBatchingScheduler(model, tokenizer, kv, clock=FakeClock())
    service = ReliableService(
        scheduler,
        clock=FakeClock(),
        config=ServiceConfig(),
        registry=registry,
        trace_sink=sink,
    )
    service.start()
    return service


def _export_text(registry) -> str:
    return registry.render()


def test_one_request_is_exported_once_with_sizes_and_timings_but_no_text(tokenizer):
    sent = []

    def transport(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(207, json={"successes": [], "errors": []})

    registry = Registry()
    exporter = LangfuseExporter(
        "http://langfuse:3000", "pk-lf-test", "sk-lf-test", registry,
        transport=httpx.MockTransport(transport),
    )
    service = _service(tokenizer, exporter.submit, registry)
    service.submit(request("trace-1", PROMPT, max_new=4))
    service.run_until_idle()
    exporter.flush()

    assert len(sent) == 1
    posted = sent[0]
    assert str(posted.url) == "http://langfuse:3000/api/public/ingestion"
    expected_auth = "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    assert posted.headers["authorization"] == expected_auth

    event = json.loads(posted.content)["batch"][0]
    assert event["type"] == "trace-create"
    body = event["body"]
    assert body["id"] == "trace-1"
    meta = body["metadata"]
    assert meta["outcome"] == "completed"
    assert meta["prompt_tokens"] > 0 and meta["generated_tokens"] > 0
    assert meta["ttft_seconds"] is not None
    # Privacy: sizes and timings only, never the prompt or the generated text.
    assert PROMPT.encode() not in posted.content
    assert 'engine_trace_exports_total{export="sent"} 1' in _export_text(registry)


def test_a_refused_or_unreachable_langfuse_never_fails_the_request(tokenizer):
    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("langfuse is down", request=req)

    registry = Registry()
    exporter = LangfuseExporter("http://langfuse:3000", "pk", "sk", registry, transport=httpx.MockTransport(down))
    service = _service(tokenizer, exporter.submit, registry)
    service.submit(request("trace-2", "hi", max_new=3))
    service.run_until_idle()
    exporter.flush()

    assert service.result("trace-2").finish_reason.value in {"eos", "length"}
    assert 'engine_trace_exports_total{export="failed"} 1' in _export_text(registry)


def test_a_full_queue_drops_traces_instead_of_blocking(tokenizer):
    gate = threading.Event()

    def blocked(req: httpx.Request) -> httpx.Response:
        gate.wait(5)
        return httpx.Response(200, json={})

    registry = Registry()
    exporter = LangfuseExporter(
        "http://langfuse:3000", "pk", "sk", registry, queue_size=1, transport=httpx.MockTransport(blocked)
    )
    record = {
        "request_id": "x", "outcome": "completed", "finish_reason": "eos", "finished_at": 1.0,
        "latency_seconds": 0.5, "queue_delay_seconds": 0.0, "ttft_seconds": 0.1,
        "tpot_seconds": 0.01, "prompt_tokens": 1, "generated_tokens": 2,
    }
    results = [exporter.submit(dict(record, request_id=f"x{i}")) for i in range(5)]
    gate.set()
    exporter.flush()
    exporter.close()

    assert results.count(False) >= 1
    assert 'engine_trace_exports_total{export="dropped"}' in _export_text(registry)
