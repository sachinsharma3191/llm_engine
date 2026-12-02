"""The real Next.js server proxies a streamed completion to the real engine stack."""

import json
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from tests.e2e.conftest import ROOT, Backend

FRONTEND = ROOT / "frontend"


@pytest.fixture(scope="module")
def stack():
    if not (FRONTEND / ".next").exists() or shutil.which("npx") is None:
        pytest.skip(
            "frontend build or npx not available; run `npm run build` in frontend/"
        )
    engine = Backend()
    engine.wait_until("/health/ready", 200)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    console = subprocess.Popen(
        ["npx", "next", "start", "-H", "127.0.0.1", "-p", str(port)],
        cwd=FRONTEND,
        env={
            "PATH": __import__("os").environ["PATH"],
            "ENGINE_API_URL": engine.base,
            "NEXT_TELEMETRY_DISABLED": "1",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base}/api/models", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.5)
    else:
        console.kill()
        engine.stop()
        pytest.skip("next start did not come up in time")
    try:
        yield base
    finally:
        console.terminate()
        console.wait(timeout=15)
        engine.stop()


def test_the_console_streams_a_completion_through_the_proxy(stack):
    frames = []
    with httpx.stream(
        "POST",
        f"{stack}/api/completions",
        json={"prompt": "through the proxy", "max_tokens": 4, "stream": True},
        timeout=60,
    ) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data: "):
                frames.append(line[6:])
    assert frames[-1] == "[DONE]"
    tokens = [
        json.loads(f)["choices"][0]["text"]
        for f in frames[:-1]
        if json.loads(f)["choices"][0]["text"]
    ]
    assert tokens


def test_the_console_lists_models_from_the_engine(stack):
    models = httpx.get(f"{stack}/api/models", timeout=10).json()
    assert models["data"][0]["id"] == "tiny-harness"
