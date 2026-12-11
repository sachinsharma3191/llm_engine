"""Per-request traces exported to Langfuse, without blocking the request path.

Records are queued and posted by one background thread. A full queue or a failed post
is counted (engine_trace_exports_total{export=dropped|failed}); it never slows or fails
a request. Prompt and completion text are not exported, only sizes and timings.
"""

from __future__ import annotations

import base64
import datetime as dt
import logging
import queue
import threading
import uuid
from collections.abc import Callable

import httpx

from custom_lllm_infereence_engine.observability.metrics import Registry

log = logging.getLogger(__name__)
_STOP = object()


def _iso(seconds: float) -> str:
    return dt.datetime.fromtimestamp(seconds, tz=dt.UTC).isoformat()


def request_trace(record: dict) -> dict:
    """One Langfuse trace-create event for a terminal request record."""
    return {
        "id": str(uuid.uuid4()),
        "type": "trace-create",
        "timestamp": _iso(record["finished_at"]),
        "body": {
            "id": record["request_id"],
            "name": "completion",
            "timestamp": _iso(record["finished_at"] - (record["latency_seconds"] or 0.0)),
            "metadata": {
                "outcome": record["outcome"],
                "finish_reason": record["finish_reason"],
                "prompt_tokens": record["prompt_tokens"],
                "generated_tokens": record["generated_tokens"],
                "queue_delay_seconds": record["queue_delay_seconds"],
                "ttft_seconds": record["ttft_seconds"],
                "tpot_seconds": record["tpot_seconds"],
                "latency_seconds": record["latency_seconds"],
            },
        },
    }


class LangfuseExporter:
    """Background poster for request traces. ``submit`` never blocks."""

    def __init__(
        self,
        host: str,
        public_key: str,
        secret_key: str,
        registry: Registry,
        *,
        queue_size: int = 512,
        timeout: float = 3.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._endpoint = host.rstrip("/") + "/api/public/ingestion"
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._headers = {"authorization": f"Basic {token}", "content-type": "application/json"}
        self._client = httpx.Client(transport=transport, timeout=timeout)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._exports = registry.counter(
            "engine_trace_exports_total", "Request traces by export outcome", ("export",)
        )
        self._thread = threading.Thread(target=self._run, name="langfuse-exporter", daemon=True)
        self._thread.start()

    def submit(self, record: dict) -> bool:
        """Queue one terminal request. Returns False (and counts a drop) when the queue is full."""
        try:
            self._queue.put_nowait(request_trace(record))
            return True
        except queue.Full:
            self._exports.inc(export="dropped")
            return False

    def flush(self) -> None:
        """Wait until everything queued so far has been posted (for tests and shutdown)."""
        self._queue.join()

    def close(self) -> None:
        self._queue.put(_STOP)
        self._thread.join(timeout=10)
        self._client.close()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                self._post(item)
            finally:
                self._queue.task_done()

    def _post(self, event: dict) -> None:
        try:
            response = self._client.post(
                self._endpoint, headers=self._headers, json={"batch": [event]}
            )
            if response.status_code in (200, 201, 207):
                self._exports.inc(export="sent")
            else:
                self._exports.inc(export="failed")
                log.warning("trace export refused with HTTP %s", response.status_code)
        except Exception as exc:  # noqa: BLE001 - any failure is a counted drop, never a dead worker
            self._exports.inc(export="failed")
            log.warning("trace export failed: %s", type(exc).__name__)


TraceSink = Callable[[dict], object]
