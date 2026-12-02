"""Bounded loopback transport with acknowledgement, idempotency and timeouts.

The receiver checks each frame's checksum and hands the payload to a handler.
Every payload is identified by ``(request_id, digest)``. A repeat is acknowledged
as ``duplicate`` and never re-applied, so a retried send cannot create a second
decode. Each ack names the request it answers, so the sender matches it by
request rather than by arrival order.
"""

import hashlib
import json
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from . import frames

Handler = Callable[[bytes], tuple[str, str]]  # payload -> (status, detail)


class TransportError(ConnectionError):
    """The sender could not complete a transfer: timeout, closed link, or bad ack."""


@dataclass
class TransportStats:
    sends: int = 0
    bytes_sent: int = 0
    seconds: float = 0.0
    duplicates: int = 0
    rejected: int = 0
    last_latency: float | None = None
    samples: list[float] = field(default_factory=list)


class LoopbackReceiver:

    def __init__(
        self,
        handler: Handler,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout: float = 10.0,
    ) -> None:
        self._handler = handler
        self._timeout = timeout
        self._seen: dict[tuple[str, str], tuple[str, str]] = {}
        self._lock = threading.Lock()
        self._listener = socket.create_server((host, port))
        self._listener.settimeout(0.2)
        self.address = self._listener.getsockname()
        self._stopping = threading.Event()
        self._thread = threading.Thread(
            target=self._serve, name="kv-loopback", daemon=True
        )
        self._thread.start()

    def _serve(self) -> None:
        while not self._stopping.is_set():
            try:
                conn, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with conn:
                conn.settimeout(self._timeout)
                try:
                    ack = self._process(conn)
                    conn.sendall(frames.pack(json.dumps(ack).encode()))
                except (frames.FrameError, OSError) as exc:
                    try:
                        error = {
                            "request_id": None,
                            "status": "rejected",
                            "detail": str(exc),
                        }
                        conn.sendall(frames.pack(json.dumps(error).encode()))
                    except OSError:
                        pass

    def _process(self, conn: socket.socket) -> dict:
        payload = frames.read_frame(conn)
        digest = hashlib.sha256(payload).hexdigest()
        request_id = _request_id(payload)
        with self._lock:
            known = self._seen.get((request_id, digest))
            if known is not None:
                status, detail = "duplicate", known[1]
            else:
                status, detail = self._handler(payload)
                if status == "ok":
                    self._seen[(request_id, digest)] = (status, detail)
        return {"request_id": request_id, "status": status, "detail": detail}

    def close(self) -> None:
        self._stopping.set()
        self._thread.join(timeout=5.0)
        self._listener.close()


def _request_id(payload: bytes) -> str:
    """Peek the request ID from a packet header without trusting the rest of it."""
    try:
        length = int.from_bytes(payload[:8], "little")
        header = json.loads(payload[8 : 8 + length])
        return str(json.loads(header["__metadata__"]["handoff"])["request_id"])
    except (KeyError, ValueError, TypeError):
        return "<unparsed>"


class LoopbackSender:

    def __init__(self, address: tuple[str, int], *, timeout: float = 10.0) -> None:
        self._address = address
        self._timeout = timeout
        self.stats = TransportStats()

    def send(self, payload: bytes) -> dict:
        started = time.perf_counter()
        try:
            with socket.create_connection(self._address, timeout=self._timeout) as sock:
                sock.sendall(frames.pack(payload))
                ack = json.loads(frames.read_frame(sock))
        except (OSError, frames.FrameError, json.JSONDecodeError) as exc:
            raise TransportError(f"transfer failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        self.stats.sends += 1
        self.stats.bytes_sent += len(payload)
        self.stats.seconds += elapsed
        self.stats.last_latency = elapsed
        self.stats.samples.append(elapsed)
        if ack["status"] == "duplicate":
            self.stats.duplicates += 1
        if ack["status"] == "rejected":
            self.stats.rejected += 1
        return ack


class InProcessTransport:
    """Same contract as loopback, without sockets. Used for colocated reference runs."""

    def __init__(self, handler: Handler) -> None:
        self._handler = handler
        self._seen: dict[tuple[str, str], tuple[str, str]] = {}
        self.stats = TransportStats()

    def send(self, payload: bytes) -> dict:
        started = time.perf_counter()
        request_id = _request_id(payload)
        digest = hashlib.sha256(payload).hexdigest()
        if (request_id, digest) in self._seen:
            status, detail = "duplicate", self._seen[(request_id, digest)][1]
        else:
            status, detail = self._handler(payload)
            if status == "ok":
                self._seen[(request_id, digest)] = (status, detail)
        elapsed = time.perf_counter() - started
        self.stats.sends += 1
        self.stats.bytes_sent += len(payload)
        self.stats.seconds += elapsed
        self.stats.last_latency = elapsed
        self.stats.samples.append(elapsed)
        if status == "duplicate":
            self.stats.duplicates += 1
        if status == "rejected":
            self.stats.rejected += 1
        return {"request_id": request_id, "status": status, "detail": detail}
