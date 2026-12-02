"""Structured JSON event log. Request content is dropped unless explicitly enabled."""

import json
import time
from collections.abc import Callable

CONTENT_FIELDS = frozenset({"prompt", "text", "generated_text", "messages"})


class EventLog:

    def __init__(
        self,
        sink: Callable[[str], None] | None = None,
        *,
        log_content: bool = False,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sink = sink or (lambda line: None)
        self._log_content = log_content
        self._clock = clock
        self.lines: list[str] = []

    def event(self, name: str, **fields) -> None:
        if not self._log_content:
            redacted = sorted(key for key in fields if key in CONTENT_FIELDS)
            for key in redacted:
                fields.pop(key)
        record = {"ts": self._clock(), "event": name, **fields}
        line = json.dumps(record, sort_keys=True, default=str)
        self.lines.append(line)
        self._sink(line)
