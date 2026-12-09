"""Append-only JSON Lines history for one layer, rotated by size.

Each line is one sample, written by a background sampler and never on the request
path. Rotation keeps one older file. A torn last line from a crash mid-write is
skipped on read, so history needs no repair after a restart.
"""

import json
import os
import threading
from collections import deque
from pathlib import Path

LAYERS = ("backend", "gateway")
MAX_READ_LIMIT = 5000
DEFAULT_MAX_BYTES = 20 * 1024 * 1024


class HistoryRecorder:

    def __init__(
        self,
        directory: str | os.PathLike,
        layer: str,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}")
        if max_bytes < 1024:
            raise ValueError("max_bytes must be at least 1024")
        self.layer = layer
        self.max_bytes = max_bytes
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self.path = self._directory / f"{layer}.jsonl"
        self._older = self._directory / f"{layer}.jsonl.1"
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
        with self._lock:
            if self.path.exists() and self.path.stat().st_size + len(line) > self.max_bytes:
                os.replace(self.path, self._older)
            with self.path.open("a", encoding="utf-8") as handle:
                if self._ends_mid_line():
                    # A crash left a partial line; close it so this sample starts cleanly.
                    handle.write("\n")
                handle.write(line)

    def _ends_mid_line(self) -> bool:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return False
        with self.path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            return handle.read(1) != b"\n"

    def read_last(self, limit: int) -> list[dict]:
        """The newest ``limit`` samples, oldest first. Unparseable lines are skipped."""
        if not 1 <= limit <= MAX_READ_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_READ_LIMIT}")
        rows: deque[dict] = deque(maxlen=limit)
        with self._lock:
            for path in (self._older, self.path):
                if not path.exists():
                    continue
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            value = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(value, dict):
                            rows.append(value)
        return list(rows)
