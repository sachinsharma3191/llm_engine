"""Process-level harness: the real serving app under uvicorn, on the offline tiny model."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
ADMIN_TOKEN = "e2e-admin-token"
TINY_BUILDER = "custom_lllm_infereence_engine.harness.tiny:build_tiny_bundle"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Backend:

    def __init__(self, builder: str = TINY_BUILDER, **env: str) -> None:
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        environment = {
            **os.environ,
            "ENGINE_BUILDER": builder,
            "ENGINE_ADMIN_TOKEN": ADMIN_TOKEN,
            "ENGINE_BLOCK_SIZE": "4",
            "ENGINE_NUM_BLOCKS": "256",
            "ENGINE_DEADLINE_SECONDS": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            **env,
        }
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "custom_lllm_infereence_engine.serving.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--timeout-graceful-shutdown",
                "10",
            ],
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

    def client(self, **kwargs) -> httpx.Client:
        return httpx.Client(base_url=self.base, timeout=60, **kwargs)

    def wait_until(
        self, path: str, status: int, timeout: float = 120.0
    ) -> httpx.Response:
        deadline = time.monotonic() + timeout
        last = None
        with self.client() as http:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise AssertionError(
                        f"backend exited early with {self.process.returncode}"
                    )
                try:
                    last = http.get(path)
                    if last.status_code == status:
                        return last
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
        raise AssertionError(
            f"{path} never returned {status}; last={last and last.status_code}"
        )

    def stop(self, timeout: float = 30.0) -> int:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        return self.process.returncode

    def assert_graceful_exit(self, returncode: int) -> None:
        """uvicorn re-raises the SIGTERM it caught, so a graceful stop reads as -SIGTERM."""
        output = self.log()
        assert returncode in (0, -signal.SIGTERM), f"unexpected exit {returncode}"
        assert (
            "Application shutdown complete" in output
            or "Finished server process" in output
        ), output

    def log(self) -> str:
        if self.process.stdout is None or self.process.poll() is None:
            return ""
        return self.process.stdout.read().decode(errors="replace")[-4000:]


@pytest.fixture(scope="module")
def backend():
    server = Backend()
    try:
        server.wait_until("/health/ready", 200)
        yield server
    finally:
        server.stop()


@pytest.fixture
def fresh_backend():
    server = Backend()
    try:
        server.wait_until("/health/ready", 200)
        yield server
    finally:
        server.stop()
