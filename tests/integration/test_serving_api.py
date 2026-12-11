"""Phase 7 acceptance: ASGI contract, validation, stream equivalence, overload, disconnect.

Contract checks use Starlette's TestClient. Overload, disconnect and startup
readiness need concurrent connections, so they run against a real uvicorn server
in a thread. Everything uses the seeded tiny model over a byte tokenizer.
"""

import json
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.observability import EventLog, Registry
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig
from custom_lllm_infereence_engine.serving import ServingSettings, create_app
from custom_lllm_infereence_engine.serving.runtime import ServiceBundle
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

PROMPT = "serving contract prompt"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("serve_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def settings(**overrides) -> ServingSettings:
    values = dict(
        model_id="tiny/model",
        dtype="float32",
        block_size=4,
        num_blocks=256,
        max_concurrent_requests=4,
        max_prompt_chars=400,
        max_new_tokens_limit=32,
        default_deadline_seconds=None,
        stream_idle_timeout_seconds=30.0,
        state_db=":memory:",
        # No background sampling and no history files in tests; the history tests opt in.
        reports_dir=None,
        report_sample_seconds=0.0,
    )
    values.update(overrides)
    return ServingSettings(**values)


def make_builder(
    tokenizer,
    *,
    delay_event: threading.Event | None = None,
    fail: bool = False,
    step_delay: float = 0.0,
):
    def build(cfg: ServingSettings) -> ServiceBundle:
        if delay_event is not None:
            delay_event.wait(timeout=30)
        if fail:
            raise RuntimeError("checkpoint missing")
        model = build_tiny_model(seed=0).eval()
        if step_delay:
            # Slow every forward pass so a request stays in flight long enough to test overlap.
            model.register_forward_pre_hook(lambda module, args: time.sleep(step_delay))
        spec = KVCacheSpec.from_model_config(
            model.config, compute_dtype=torch.float32, block_size=cfg.block_size
        )
        kv = KVCacheManager(spec, cfg.num_blocks, device="cpu", model_key="tiny@rev0")
        scheduler = ContinuousBatchingScheduler(
            model,
            tokenizer,
            kv,
            policy=AdmissionPolicy(
                max_active_sequences=cfg.max_active_sequences,
                max_waiting=cfg.max_waiting,
                max_tokens_per_step=cfg.max_tokens_per_step,
                prefill_chunk_size=cfg.prefill_chunk_size,
            ),
        )
        service = ReliableService(
            scheduler,
            clock=time.monotonic,
            config=ServiceConfig(default_deadline_seconds=cfg.default_deadline_seconds),
            registry=Registry(),
            log=EventLog(),
        )
        service.start()
        return ServiceBundle(
            service=service,
            tokenizer=tokenizer,
            model_id=cfg.model_id,
            device="cpu",
            dtype="float32",
        )

    return build


def engine_reference(tokenizer, prompt: str, max_new: int, seed=None):
    model = build_tiny_model(seed=0).eval()
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=torch.float32, block_size=4
    )
    engine = GenerationEngine(model, tokenizer)
    request = InferenceRequest(
        prompt=prompt,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )
    return engine.generate(request, seed=seed)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ServerThread:

    def __init__(self, app, port: int | None = None):
        self.port = port or free_port()
        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=self.port,
                log_level="warning",
                lifespan="on",
            )
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        # Lifespan can block while a model loads, so wait for the socket, not for "started".
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("uvicorn did not listen")

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=15)


def wait_until_ready(test_client, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test_client.get("/health/ready").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError("engine never became ready")


@pytest.fixture
def client(tokenizer):
    app = create_app(settings(), builder=make_builder(tokenizer))
    with TestClient(app) as test_client:
        wait_until_ready(test_client)
        yield test_client


class TestContract:

    def test_liveness_and_readiness_report_device_and_dtype(self, client):
        assert client.get("/health/live").json() == {"live": True}
        ready = client.get("/health/ready")
        body = ready.json()
        assert ready.status_code == 200
        assert (
            body["ready"] is True
            and body["device"] == "cpu"
            and body["dtype"] == "float32"
        )

    def test_models_lists_the_served_model(self, client):
        body = client.get("/v1/models").json()
        assert body["object"] == "list" and body["data"][0]["id"] == "tiny/model"
        assert body["data"][0]["chat_template"] is False
        assert body["data"][0]["chat_template"] is False

    def test_non_streaming_completion_matches_the_engine(self, client, tokenizer):
        expected = engine_reference(tokenizer, PROMPT, 6)
        response = client.post(
            "/v1/completions", json={"prompt": PROMPT, "max_tokens": 6}
        )
        assert response.status_code == 200
        choice = response.json()["choices"][0]
        assert choice["token_ids"] == list(expected.generated_token_ids)
        assert choice["text"] == expected.text
        assert choice["finish_reason"] == "length"
        usage = response.json()["usage"]
        assert usage["completion_tokens"] == 6
        assert usage["total_tokens"] == usage["prompt_tokens"] + 6

    def test_streaming_is_ordered_and_equals_the_non_streaming_text(self, client):
        plain = client.post(
            "/v1/completions", json={"prompt": PROMPT, "max_tokens": 6}
        ).json()["choices"][0]
        with client.stream(
            "POST",
            "/v1/completions",
            json={"prompt": PROMPT, "max_tokens": 6, "stream": True},
        ) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            frames = [
                line[6:] for line in response.iter_lines() if line.startswith("data: ")
            ]
        assert frames[-1] == "[DONE]"
        chunks = [json.loads(frame) for frame in frames[:-1]]
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        assert all(
            chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1]
        )
        streamed = "".join(chunk["choices"][0]["text"] for chunk in chunks)
        assert streamed == plain["text"]

    def test_seeded_sampling_is_reproducible_over_the_api(self, client):
        body = {
            "prompt": PROMPT,
            "max_tokens": 6,
            "temperature": 1.0,
            "top_k": 8,
            "seed": 11,
        }
        first = client.post("/v1/completions", json=body).json()["choices"][0][
            "token_ids"
        ]
        second = client.post("/v1/completions", json=body).json()["choices"][0][
            "token_ids"
        ]
        assert first == second

    def test_a_tiny_deadline_reports_timeout_as_a_finish_reason(self, client):
        response = client.post(
            "/v1/completions",
            json={"prompt": PROMPT, "max_tokens": 30, "timeout_seconds": 0.000001},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["finish_reason"] == "timeout"

    def test_chat_is_refused_without_a_verified_template(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 501
        assert response.json()["error"]["type"] == "chat_template_unavailable"

    def test_metrics_endpoint_exposes_terminal_counters(self, client):
        client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
        text = client.get("/metrics").text
        assert 'engine_requests_total{outcome="completed"}' in text

    def test_healthy_traffic_has_good_responses_and_no_bad_series(self, client):
        for _ in range(3):
            client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
        text = client.get("/metrics").text
        assert 'engine_http_outcomes_total{sli="good",reason="ok"} 3' in text
        # Healthy traffic never creates the failure series, so it cannot read as a burn.
        assert 'sli="bad"' not in text
        assert "engine_process_peak_rss_bytes" in text

    def test_breaker_open_503_is_refused_and_counted_against_availability(self, client):
        from custom_lllm_infereence_engine.reliability import BreakerState

        service = client.app.state.engine["runtime"].bundle.service
        breaker = service._breaker
        for _ in range(service._config.breaker.failure_threshold):
            breaker.record_failure()
        assert breaker.state is BreakerState.OPEN
        refused = client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
        assert refused.status_code == 503
        assert refused.json()["error"]["type"] == "breaker_open"
        text = client.get("/metrics").text
        assert 'engine_http_outcomes_total{sli="bad",reason="breaker_open"} 1' in text
        assert service.slo.report()["http_unavailable"] == 1

    def test_inference_refused_during_a_model_switch_counts_against_availability(
        self, client
    ):
        client.app.state.engine["switching"] = True
        try:
            refused = client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2})
        finally:
            client.app.state.engine["switching"] = False
        assert refused.status_code == 503
        assert refused.json()["error"]["type"] == "switching_model"
        text = client.get("/metrics").text
        assert 'engine_http_outcomes_total{sli="bad",reason="switching_model"} 1' in text

    @pytest.mark.parametrize(
        "body",
        [
            {"prompt": ""},
            {"prompt": PROMPT, "max_tokens": 0},
            {"prompt": PROMPT, "max_tokens": 10_000},
            {"prompt": PROMPT, "temperature": 9.0},
            {"prompt": PROMPT, "top_p": 0.0},
            {"prompt": PROMPT, "unknown_field": 1},
            {"prompt": "x" * 500, "max_tokens": 2},
        ],
    )
    def test_invalid_requests_get_a_stable_error_shape(self, client, body):
        response = client.post("/v1/completions", json=body)
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request" and error["message"]

    def test_engine_core_does_not_import_the_web_stack(self):
        code = (
            "import sys; sys.modules['fastapi'] = None; sys.modules['uvicorn'] = None;"
            "import custom_lllm_infereence_engine.engine.runtime.engine as e;"
            "import custom_lllm_infereence_engine.reliability as r;"
            "print('engine-ok')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0 and "engine-ok" in result.stdout, result.stderr


class TestStartupAndFailure:

    def test_startup_failure_is_reported_not_hidden(self, tokenizer):
        app = create_app(settings(), builder=make_builder(tokenizer, fail=True))
        with TestClient(app) as test_client:
            deadline = time.monotonic() + 30
            ready = test_client.get("/health/ready")
            while (
                "checkpoint missing" not in str(ready.json())
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
                ready = test_client.get("/health/ready")
            assert (
                ready.status_code == 503
                and "checkpoint missing" in ready.json()["reasons"][0]
            )
            completion = test_client.post("/v1/completions", json={"prompt": PROMPT})
            assert (
                completion.status_code == 503
                and completion.json()["error"]["type"] == "not_ready"
            )

    def test_readiness_is_false_while_the_model_is_loading(self, tokenizer):
        gate = threading.Event()
        app = create_app(settings(), builder=make_builder(tokenizer, delay_event=gate))
        server = ServerThread(app)
        try:
            with httpx.Client(base_url=server.base, timeout=10) as http:
                assert http.get("/health/live").json() == {
                    "live": True,
                    "state": "starting",
                }
                assert http.get("/health/ready").status_code == 503
                gate.set()
                deadline = time.monotonic() + 30
                while (
                    http.get("/health/ready").status_code != 200
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.1)
                assert http.get("/health/ready").status_code == 200
        finally:
            gate.set()
            server.stop()


class TestConcurrencyAndDisconnect:

    def test_overload_is_refused_with_429_and_recovers(self, tokenizer):
        app = create_app(
            settings(max_concurrent_requests=1),
            builder=make_builder(tokenizer, step_delay=0.05),
        )
        server = ServerThread(app)
        try:
            with httpx.Client(base_url=server.base, timeout=30) as http:
                with http.stream(
                    "POST",
                    "/v1/completions",
                    json={"prompt": PROMPT, "max_tokens": 30, "stream": True},
                ) as held:
                    assert held.status_code == 200
                    lines = held.iter_lines()
                    next(lines)
                    refused = http.post(
                        "/v1/completions", json={"prompt": PROMPT, "max_tokens": 2}
                    )
                    assert refused.status_code == 429
                    assert refused.json()["error"]["type"] == "overloaded"
                    shed = http.get("/metrics").text
                    assert (
                        'engine_http_outcomes_total{sli="bad",reason="overloaded"} 1'
                        in shed
                    )
                ok = http.post(
                    "/v1/completions", json={"prompt": PROMPT, "max_tokens": 2}
                )
                assert ok.status_code == 200
        finally:
            server.stop()

    def test_a_client_disconnect_cancels_and_releases_everything(self, tokenizer):
        app = create_app(settings(), builder=make_builder(tokenizer, step_delay=0.05))
        server = ServerThread(app)
        try:
            with httpx.Client(base_url=server.base, timeout=30) as http:
                with http.stream(
                    "POST",
                    "/v1/completions",
                    json={"prompt": PROMPT, "max_tokens": 30, "stream": True},
                ) as held:
                    lines = held.iter_lines()
                    next(lines)
            runtime = app.state.engine["runtime"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                service_obj = runtime.bundle.service
                if (
                    service_obj._scheduler._kv.stats()["sequences"] == 0
                    and not service_obj._scheduler.has_work()
                ):
                    break
                time.sleep(0.1)
            kv = runtime.bundle.service._scheduler._kv
            assert kv.stats()["sequences"] == 0
            assert kv.allocator.counts()["active"] == 0
            assert runtime.bundle.service.terminals.by_reason.get("cancelled") == 1
        finally:
            server.stop()


class TestChatShape:
    """Chat responses use message/delta, and the guard system prompt reaches the template."""

    @pytest.fixture
    def chat_client(self, tokenizer):
        from transformers import PreTrainedTokenizerFast  # noqa: F401 - loaded via the tokenizer below

        templated = TokenizerManager(TokenizerConfig(tokenizer.config.model_id, local_files_only=True))
        templated.tokenizer.chat_template = (
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}"
        )
        app = create_app(settings(system_prompt=""), builder=make_builder(templated))
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            yield test_client

    def test_non_streaming_chat_returns_a_message(self, chat_client):
        body = chat_client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
        ).json()
        choice = body["choices"][0]
        assert body["object"] == "chat.completion"
        assert choice["message"]["role"] == "assistant" and "text" not in choice

    def test_the_guard_system_prompt_is_inserted_when_configured(self, tokenizer):
        templated = TokenizerManager(TokenizerConfig(tokenizer.config.model_id, local_files_only=True))
        templated.tokenizer.chat_template = (
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}"
        )
        message = [{"role": "user", "content": "q"}]
        counts = {}
        for name, prompt in (("off", ""), ("on", "GUARD")):
            app = create_app(settings(system_prompt=prompt), builder=make_builder(templated))
            with TestClient(app) as test_client:
                wait_until_ready(test_client)
                body = test_client.post("/v1/chat/completions", json={"messages": message, "max_tokens": 2}).json()
                counts[name] = body["usage"]["prompt_tokens"]
        assert counts["on"] > counts["off"]

    def test_streaming_chat_uses_deltas(self, chat_client):
        import json as _json

        with chat_client.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "go"}], "max_tokens": 3, "stream": True},
        ) as response:
            frames = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
        chunks = [_json.loads(f) for f in frames[:-1]]
        assert chunks and all(c["object"] == "chat.completion.chunk" for c in chunks)
        assert all("delta" in c["choices"][0] for c in chunks)


class TestSilentEngine:

    def test_a_silent_engine_ends_the_stream_with_a_timeout_event(self, tokenizer):
        # Each forward pass takes far longer than the idle timeout, so the stream must
        # end with a timeout error and [DONE] instead of waiting on the engine forever.
        app = create_app(
            settings(stream_idle_timeout_seconds=0.3),
            builder=make_builder(tokenizer, step_delay=3.0),
        )
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            started = time.monotonic()
            with test_client.stream(
                "POST",
                "/v1/completions",
                json={"prompt": PROMPT, "max_tokens": 4, "stream": True},
            ) as response:
                lines = [line for line in response.iter_lines() if line]
            assert time.monotonic() - started < 10
        assert lines[-1] == "data: [DONE]"
        error_index = lines.index("event: error")
        payload = json.loads(lines[error_index + 1][len("data: ") :])
        assert payload["type"] == "timeout"
        assert "no progress" in payload["message"]


class TestChatEnd:

    def _templated(self, tokenizer):
        templated = TokenizerManager(TokenizerConfig(tokenizer.config.model_id, local_files_only=True))
        templated.tokenizer.chat_template = (
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}"
        )
        return templated

    def test_ending_one_chat_stops_only_that_chat(self, tokenizer):
        app = create_app(
            settings(system_prompt=""),
            builder=make_builder(self._templated(tokenizer), step_delay=0.05),
        )
        server = ServerThread(app)
        message = [{"role": "user", "content": "hi"}]
        try:
            with httpx.Client(base_url=server.base, timeout=30) as http:
                with http.stream(
                    "POST", "/v1/chat/completions",
                    json={"messages": message, "max_tokens": 30, "stream": True, "chat_id": "alpha"},
                ) as alpha, http.stream(
                    "POST", "/v1/chat/completions",
                    json={"messages": message, "max_tokens": 10, "stream": True, "chat_id": "beta"},
                ) as beta:
                    assert alpha.status_code == 200, alpha.read()
                    assert beta.status_code == 200, beta.read()
                    alpha_lines = alpha.iter_lines()
                    beta_lines = beta.iter_lines()
                    next(alpha_lines)
                    next(beta_lines)
                    ended = http.post("/v1/chat/end", json={"chat_id": "alpha"}).json()
                    assert ended == {"chat_id": "alpha", "cancelled": 1}
                    alpha_rest = [line for line in alpha_lines if line]
                    beta_rest = [line for line in beta_lines if line]
            # Alpha was cut short; beta carried on to its own finish.
            assert alpha_rest[-1] == "data: [DONE]"
            assert sum('"content"' in line for line in alpha_rest) < 29
            assert beta_rest[-1] == "data: [DONE]"
            assert not any(line == "event: error" for line in beta_rest)
            assert any('"finish_reason": "length"' in line for line in beta_rest)
        finally:
            server.stop()

    def test_an_unknown_chat_cancels_nothing_and_a_bad_id_is_refused(self, tokenizer):
        app = create_app(settings(system_prompt=""), builder=make_builder(self._templated(tokenizer)))
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            assert test_client.post("/v1/chat/end", json={"chat_id": "nobody"}).json()["cancelled"] == 0
            refused = test_client.post("/v1/chat/end", json={"chat_id": "bad id!"})
            assert refused.status_code == 400
            assert refused.json()["error"]["type"] == "invalid_request"


class TestContinuationAndCeiling:

    def test_continue_text_is_part_of_the_prompt_and_the_reply_carries_on(self, tokenizer):
        templated = TokenizerManager(TokenizerConfig(tokenizer.config.model_id, local_files_only=True))
        templated.tokenizer.chat_template = (
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}"
        )
        app = create_app(settings(system_prompt=""), builder=make_builder(templated))
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            message = [{"role": "user", "content": "q"}]
            plain = test_client.post("/v1/chat/completions", json={"messages": message, "max_tokens": 2}).json()
            cont = test_client.post(
                "/v1/chat/completions",
                json={"messages": message, "max_tokens": 2, "continue_text": "partial reply"},
            )
            assert cont.status_code == 200
            assert cont.json()["usage"]["prompt_tokens"] > plain["usage"]["prompt_tokens"]

    def test_a_long_reply_budget_is_accepted(self, tokenizer):
        from custom_lllm_infereence_engine.serving.settings import ServingSettings

        assert ServingSettings().max_new_tokens_limit == 4096
        app = create_app(settings(max_new_tokens_limit=4096), builder=make_builder(tokenizer))
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            # The tiny test model has a 256-token context, so 2000 output tokens are refused
            # for context, not for the ceiling. The ceiling itself is no longer the reason.
            response = test_client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 2000})
            assert response.status_code == 400
            assert response.json()["error"]["type"] == "context_exceeded"
            ok = test_client.post("/v1/completions", json={"prompt": PROMPT, "max_tokens": 200})
            assert ok.status_code == 200
