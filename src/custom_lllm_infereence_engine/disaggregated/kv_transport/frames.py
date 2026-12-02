"""Wire framing: magic, length, SHA-256 digest, then payload. Bounded and checksummed."""

import hashlib
import socket
import struct

MAGIC = b"KVH1"
HEADER = struct.Struct("<4sQ32s")
MAX_FRAME_BYTES = 256 * 1024 * 1024


class FrameError(ConnectionError):
    """A frame was truncated, oversized, or failed its checksum."""


def pack(payload: bytes) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise FrameError("payload exceeds the frame limit")
    return HEADER.pack(MAGIC, len(payload), hashlib.sha256(payload).digest()) + payload


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise FrameError("connection closed before the frame was complete")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(sock: socket.socket) -> bytes:
    magic, length, digest = HEADER.unpack(_recv_exact(sock, HEADER.size))
    if magic != MAGIC:
        raise FrameError("bad frame magic")
    if length > MAX_FRAME_BYTES:
        raise FrameError("declared frame length exceeds the limit")
    payload = _recv_exact(sock, length)
    if hashlib.sha256(payload).digest() != digest:
        raise FrameError("frame checksum mismatch")
    return payload
