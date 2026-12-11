"""Runs load tests in the background and keeps their status and reports on disk.

One test runs at a time, so a test cannot stack on another. Each run has a directory
under <reports>/loadtests/<id>/ holding status.json and, once complete, loadtest.json
and summary.md. A run that was still going when the process stopped is marked
"interrupted" on the next start.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import secrets
import threading
from pathlib import Path

from custom_lllm_infereence_engine.performance_toolkit.loadtest import (
    LoadTestError,
    LoadTestSpec,
    run,
    write_report,
)

RUN_ID = re.compile(r"^lt-[0-9a-f]{16}$")


class LoadTestBusy(RuntimeError):
    """Another load test is still running."""


class LoadTestRunner:

    def __init__(self, root: Path, target: str, *, execute=run) -> None:
        self._root = root
        self._target = target
        self._execute = execute
        self._lock = threading.Lock()
        self._current: str | None = None
        self._root.mkdir(parents=True, exist_ok=True)
        for status in self.list():
            if status["state"] in ("queued", "running"):
                self._save(status["id"], {**status, "state": "interrupted"})

    def start(self, body: dict) -> dict:
        spec = LoadTestSpec.from_dict(body)  # raises LoadTestError on bad input
        with self._lock:
            if self._current is not None:
                raise LoadTestBusy(f"load test {self._current} is still running")
            run_id = "lt-" + secrets.token_hex(8)
            self._current = run_id
        created = {
            "id": run_id,
            "state": "queued",
            "name": spec.name,
            "created_at": _now(),
            "requests": spec.requests,
            "mode": spec.mode,
        }
        self._save(run_id, created)
        threading.Thread(target=self._run, args=(run_id, spec), name=run_id, daemon=True).start()
        return created

    def status(self, run_id: str) -> dict | None:
        if not RUN_ID.match(run_id):
            return None
        path = self._dir(run_id) / "status.json"
        if not path.exists():
            return None
        status = json.loads(path.read_text())
        if status.get("state") == "completed":
            status["report"] = json.loads((self._dir(run_id) / "loadtest.json").read_text())
        return status

    def list(self) -> list[dict]:
        runs = []
        for path in sorted(self._root.glob("lt-*/status.json")):
            runs.append(json.loads(path.read_text()))
        return sorted(runs, key=lambda r: r.get("created_at", ""), reverse=True)

    def summary(self, run_id: str) -> str | None:
        if not RUN_ID.match(run_id):
            return None
        path = self._dir(run_id) / "summary.md"
        return path.read_text() if path.exists() else None

    # ------------------------------------------------------------------

    def _run(self, run_id: str, spec: LoadTestSpec) -> None:
        try:
            self._save_update(run_id, state="running", started_at=_now())
            report = self._execute(spec, self._target)
            write_report(self._dir(run_id), report)
            self._save_update(run_id, state="completed", finished_at=_now())
        except Exception as exc:  # noqa: BLE001 - recorded on the run, not raised to the thread
            self._save_update(run_id, state="failed", finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._current = None

    def _dir(self, run_id: str) -> Path:
        return self._root / run_id

    def _save(self, run_id: str, status: dict) -> None:
        directory = self._dir(run_id)
        directory.mkdir(parents=True, exist_ok=True)
        # Write to a temp file and rename, so a poll never reads a half-written status.
        temp = directory / "status.json.tmp"
        temp.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
        os.replace(temp, directory / "status.json")

    def _save_update(self, run_id: str, **changes) -> None:
        current = json.loads((self._dir(run_id) / "status.json").read_text())
        self._save(run_id, {**current, **changes})


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


__all__ = ["LoadTestBusy", "LoadTestError", "LoadTestRunner"]
