"""Two processes, one path: the gateway (main backend) relays to the model service over HTTP."""

import json
import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest

from tests.e2e.conftest import ROOT, TINY_BUILDER, Backend


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def split():
    model_service = Backend(builder=TINY_BUILDER)
    gateway_port = free_port()
    gateway = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "custom_lllm_infereence_engine.gateway.main:app",
            "--host", "127.0.0.1", "--port", str(gateway_port),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "ENGINE_MODEL_SERVICE_URL": model_service.base,
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        model_service.wait_until("/health/ready", 200)
        base = f"http://127.0.0.1:{gateway_port}"
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base}/health/ready", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        yield base, model_service
    finally:
        gateway.send_signal(signal.SIGTERM)
        try:
            gateway.wait(timeout=20)
        except subprocess.TimeoutExpired:
            gateway.kill()
        model_service.stop()


def test_a_streamed_completion_reaches_the_client_through_the_gateway(split):
    base, _ = split
    frames = []
    with httpx.stream("POST", f"{base}/v1/completions", json={"prompt": "split path", "max_tokens": 4, "stream": True}, timeout=60) as response:
        assert response.status_code == 200
        assert response.headers.get("x-accel-buffering") == "no"
        for line in response.iter_lines():
            if line.startswith("data: "):
                frames.append(line[6:])
    assert frames[-1] == "[DONE]"
    assert sum(1 for f in frames[:-1] if json.loads(f)["choices"][0]["text"]) >= 1


def test_catalog_and_models_come_from_the_model_service(split):
    base, _ = split
    catalog = httpx.get(f"{base}/v1/catalog", timeout=30).json()
    assert catalog["active"] == "tiny-harness"
    assert any(row["id"] == "Qwen/Qwen2.5-0.5B-Instruct" for row in catalog["models"])
    assert httpx.get(f"{base}/v1/models", timeout=30).json()["data"][0]["id"] == "tiny-harness"


def test_admin_calls_are_refused_without_the_token(split):
    base, _ = split
    assert httpx.post(f"{base}/admin/models/download", json={"model_id": "a/b"}, timeout=30).status_code == 401
