"""Model catalog, background downloads and model switching for the serving app.

Downloads run on worker threads and report status by job id. A load builds the
new engine in the background, drains the old one, and swaps them. Requests get a
503 while the swap is in progress, so no request can run against a half-built engine.
"""

import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace

from huggingface_hub import scan_cache_dir, snapshot_download

from .catalog import CATALOG

REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
ALLOW = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab*", "*.model"]


class ModelRequestError(ValueError):
    """The request names a model the manager will not accept."""


@dataclass
class Job:
    job_id: str
    kind: str  # download | load
    model_id: str
    status: str = "running"  # running | done | failed
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None


def validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not REPO_ID.match(model_id.strip()):
        raise ModelRequestError("model id must look like 'owner/name' (letters, digits, . _ -)")
    return model_id.strip()


class ModelManager:

    def __init__(self, settings, builder, *, install, release, active, finish):
        """Hooks into the serving app.

        ``release()`` drains and stops the running engine. ``install(bundle)`` starts
        a new one. ``active()`` names the running model. ``finish()`` always runs last.
        """
        self._settings = settings
        self._builder = builder
        self._install = install
        self._release = release
        self._active = active
        self._finish = finish
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self.loading: str | None = None
        self.last_error: str | None = None

    # ----- catalog and cache -----

    def installed_ids(self) -> set[str]:
        try:
            return {repo.repo_id for repo in scan_cache_dir().repos if repo.repo_type == "model" and repo.size_on_disk > 0}
        except Exception:  # noqa: BLE001 - an unreadable cache means nothing is marked installed
            return set()

    def catalog(self, active: str | None) -> list[dict]:
        installed = self.installed_ids()
        rows = []
        for entry in CATALOG:
            rows.append({
                "id": entry.model_id,
                "architecture": entry.architecture,
                "params_billion": entry.params_billion,
                "chat": entry.chat,
                "gated": entry.gated,
                "tested": entry.tested,
                "note": entry.note,
                "installed": entry.model_id in installed,
                "active": entry.model_id == active,
            })
        return rows

    # ----- jobs -----

    def job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def _start(self, kind: str, model_id: str, target) -> Job:
        job = Job(job_id=uuid.uuid4().hex, kind=kind, model_id=model_id)
        self._jobs[job.job_id] = job

        def run():
            try:
                target()
                job.status = "done"
            except Exception as exc:  # noqa: BLE001 - reported on the job, never raised to a thread
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.finished = time.time()

        threading.Thread(target=run, name=f"{kind}-{job.job_id[:8]}", daemon=True).start()
        return job

    def download(self, model_id: str) -> Job:
        model_id = validate_model_id(model_id)
        return self._start("download", model_id, lambda: snapshot_download(repo_id=model_id, allow_patterns=ALLOW))

    def load(self, model_id: str) -> Job:
        model_id = validate_model_id(model_id)
        with self._lock:
            if self.loading is not None:
                raise ModelRequestError(f"already loading {self.loading}")
            self.loading = model_id
            self.last_error = None

        def switch():
            # Release first: two models at once do not fit in a small Docker VM.
            previous = self._active()
            try:
                self._release()
                try:
                    bundle = self._builder(replace(self._settings, model_id=model_id))
                except Exception:
                    if previous:  # put the previous model back before reporting the failure
                        self._install(self._builder(replace(self._settings, model_id=previous)))
                    raise
                self._install(bundle)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self.loading = None
                self._finish()

        return self._start("load", model_id, switch)
