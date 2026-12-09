"""Incremental SSE framing for the gateway relay.

The gateway forwards bytes unchanged and only observes them. An SSE event ends at a
blank line (``\\n\\n`` or ``\\r\\n\\r\\n``), and the stream is complete only when an event's
data is exactly ``[DONE]``. Text that merely contains ``[DONE]`` does not count, because
generated text is JSON-encoded inside ``data:`` and never equals the sentinel on its own.

Memory is bounded: an event longer than ``max_event_bytes`` is discarded while it is
read, and the parser resumes at its end.
"""

MAX_EVENT_BYTES = 64 * 1024
_SEPARATORS = (b"\n\n", b"\r\n\r\n")


class SseObserver:

    def __init__(self, max_event_bytes: int = MAX_EVENT_BYTES) -> None:
        if max_event_bytes < 16:
            raise ValueError("max_event_bytes must be at least 16")
        self._max = max_event_bytes
        self._buffer = bytearray()
        self._discarding = False
        self.done = False
        self.error_seen = False

    def feed(self, chunk: bytes) -> None:
        """Observe one network chunk. Chunks may split events anywhere."""
        self._buffer.extend(chunk)
        while True:
            end, width = self._next_separator()
            if end < 0:
                break
            event = bytes(self._buffer[:end])
            del self._buffer[: end + width]
            if self._discarding:
                self._discarding = False
            else:
                self._observe(event)
        if self._discarding:
            # Still inside an oversized event. Keep only the last three bytes, enough to
            # recognise a blank line whose two halves arrive in different chunks.
            del self._buffer[:-3]
        elif len(self._buffer) > self._max:
            # Too long to be a control event. Drop it and skip to the next blank line.
            self._buffer.clear()
            self._discarding = True

    def _next_separator(self) -> tuple[int, int]:
        best = (-1, 0)
        for separator in _SEPARATORS:
            index = self._buffer.find(separator)
            if index >= 0 and (best[0] < 0 or index < best[0]):
                best = (index, len(separator))
        return best

    def _observe(self, event: bytes) -> None:
        kind = None
        for raw in event.split(b"\n"):
            line = raw.rstrip(b"\r")
            if line.startswith(b"event:"):
                kind = line[6:].strip()
            elif line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
                self.done = True
        if kind == b"error":
            self.error_seen = True
