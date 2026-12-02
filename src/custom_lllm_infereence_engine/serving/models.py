"""Model catalog, background downloads with progress, and in-place model switching.

Jobs and the active model are persisted in the model service's SQLite store, so
job status survives a restart. A download runs on a worker thread, and a monitor
thread records progress every two seconds: bytes on disk against the expected
total from the Hub. A load releases the running engine, builds the new one, and
rolls back to the previous model if the new one fails.
"""

import fnmatch
import json
import logging
import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from huggingface_hub import HfApi, scan_cache_dir, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

from .catalog import CATALOG

log = logging.getLogger(__name__)
INSTALLED_TTL_SECONDS = 5.0  # a short TTL: installs change rarely, and the UI polls every second
EXPECTED_TTL_SECONDS = 3600.0  # a model's file sizes on the Hub do not change

REPO_ID = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$"
)
ALLOW = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "tokenizer*",
    "merges.txt",
    "vocab*",
    "*.model",
]
PROGRESS_SECONDS = 1.0


class ModelRequestError(ValueError):
    """The request names a model the manager will not accept."""


class ModelConflictError(RuntimeError):
    """The model is in use, so it cannot be deleted now."""


class ModelNotFoundError(LookupError):
    """The model is not in the local cache."""


def _cached_revisions(model_id: str) -> list[str]:
    for repo in scan_cache_dir().repos:
        if repo.repo_type == "model" and repo.repo_id == model_id:
            return [revision.commit_hash for revision in repo.revisions]
    return []


def validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not REPO_ID.match(model_id.strip()):
        raise ModelRequestError(
            "model id must look like 'owner/name' (letters, digits, . _ -)"
        )
    return model_id.strip()


def expected_bytes(model_id: str, cache=None) -> int | None:
    """Total size of the files a download fetches, from the Hub. None if the Hub cannot say."""
    key = f"expected:{model_id}"
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    total = _expected_bytes_from_hub(model_id)
    if total and cache is not None:
        cache.set(key, total, EXPECTED_TTL_SECONDS)
    return total


def _expected_bytes_from_hub(model_id: str) -> int | None:
    try:
        info = HfApi().model_info(model_id, files_metadata=True)
    except Exception:  # noqa: BLE001 - progress is best-effort; the download still runs
        return None
    total = 0
    for sibling in info.siblings or []:
        if sibling.size and any(
            fnmatch.fnmatch(sibling.rfilename, pattern) for pattern in ALLOW
        ):
            total += sibling.size
    return total or None


def blob_bytes(model_id: str) -> int:
    """Bytes on disk for a repo's blobs, including files still downloading (``.incomplete``).

    The cache's own size figure leaves out partial files, so a large download would
    read as 0% until each file finished. Summing the blob folder shows real progress.
    """
    folder = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "blobs"
    try:
        return sum(entry.stat().st_size for entry in folder.iterdir() if entry.is_file())
    except OSError:
        return 0


class ModelManager:

    def __init__(self, settings, builder, *, store, install, release, active, finish, cache=None):
        """Hooks into the serving app.

        ``release()`` drains and stops the running engine. ``install(bundle)`` starts
        a new one. ``active()`` names the running model. ``finish()`` always runs last.
        """
        self._settings = settings
        self._builder = builder
        self._store = store
        self._install = install
        self._release = release
        self._active = active
        self._finish = finish
        self._cache = cache
        self._lock = threading.Lock()
        self._totals: dict[str, int] = {}
        self.loading: str | None = None
        self.last_error: str | None = None

    # ----- catalog -----

    def installed_ids(self) -> set[str]:
        if self._cache is not None:
            cached = self._cache.get("installed")
            if cached is not None:
                return set(cached)
        found = self._scan_installed()
        if self._cache is not None:
            self._cache.set("installed", sorted(found), INSTALLED_TTL_SECONDS)
        return found

    def _scan_installed(self) -> set[str]:
        try:
            return {
                repo.repo_id
                for repo in scan_cache_dir().repos
                if repo.repo_type == "model" and repo.size_on_disk > 0
            }
        except (
            Exception
        ):  # noqa: BLE001 - an unreadable cache means nothing is marked installed
            return set()

    def catalog(self, active: str | None) -> list[dict]:
        installed = self.installed_ids()
        progress = {}
        for job in self._store.list_jobs(status="running"):
            if job["kind"] == "download":
                progress[job["model_id"]] = self.download_progress(job["model_id"])
        return [
            {
                "id": entry.model_id,
                "architecture": entry.architecture,
                "params_billion": entry.params_billion,
                "chat": entry.chat,
                "gated": entry.gated,
                "tested": entry.tested,
                "note": entry.note,
                "installed": entry.model_id in installed,
                "active": entry.model_id == active,
                "download": progress.get(entry.model_id),
            }
            for entry in CATALOG
        ]

    # ----- jobs -----

    def job(self, job_id: str) -> dict | None:
        return self._store.get_job(job_id)

    def _run(self, job: dict, work) -> dict:
        def run():
            try:
                work(job["id"])
                self._store.update_job(
                    job["id"],
                    status="done",
                    progress=1.0 if job["kind"] == "download" else None,
                    finished=time.time(),
                )
            except (
                Exception
            ) as exc:  # noqa: BLE001 - recorded on the job, never raised to a thread
                self._store.update_job(
                    job["id"],
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    finished=time.time(),
                )

        threading.Thread(
            target=run, name=f"{job['kind']}-{job['id'][:8]}", daemon=True
        ).start()
        return job

    def delete(self, model_id: str) -> int:
        """Remove a downloaded model from the Hub cache. Returns the bytes freed.

        Refused for the active model, the model being switched to, and any model with
        a download still running. Deleting those would break a running engine or a
        download in progress.
        """
        model_id = validate_model_id(model_id)
        if model_id == self._active():
            raise ModelConflictError("that model is active; switch to another model first")
        if model_id == self.loading:
            raise ModelConflictError("that model is being loaded right now")
        if self.download_progress(model_id) is not None:
            raise ModelConflictError("that model is still downloading")
        revisions = _cached_revisions(model_id)
        if not revisions:
            raise ModelNotFoundError(f"{model_id} is not in the local cache")
        strategy = scan_cache_dir().delete_revisions(*revisions)
        strategy.execute()
        if self._cache is not None:
            self._cache.delete("installed")
        log.info("deleted %s, freed %d bytes", model_id, strategy.expected_freed_size)
        return strategy.expected_freed_size

    def download_progress(self, model_id: str) -> dict | None:
        """Live progress for a model whose download is running, or None."""
        running = [
            job
            for job in self._store.list_jobs(status="running")
            if job["kind"] == "download" and job["model_id"] == model_id
        ]
        if not running:
            return None
        total = self._totals.get(model_id)
        downloaded = blob_bytes(model_id)
        return {
            "downloaded_bytes": downloaded,
            "total_bytes": total,
            "progress": min(0.99, downloaded / total) if total else None,
        }

    def download(self, model_id: str) -> dict:
        model_id = validate_model_id(model_id)
        job = self._store.create_job("download", model_id)

        def work(job_id: str) -> None:
            total = expected_bytes(model_id, self._cache)
            if total:
                self._totals[model_id] = total
            done = threading.Event()

            def monitor() -> None:
                while not done.wait(PROGRESS_SECONDS):
                    if total:
                        self._store.update_job(
                            job_id,
                            progress=min(0.99, blob_bytes(model_id) / total),
                        )

            watcher = threading.Thread(target=monitor, daemon=True)
            watcher.start()
            try:
                snapshot_download(repo_id=model_id, allow_patterns=ALLOW)
            finally:
                done.set()

        return self._run(job, work)

    def load(self, model_id: str) -> dict:
        model_id = validate_model_id(model_id)
        with self._lock:
            if self.loading is not None:
                raise ModelRequestError(f"already loading {self.loading}")
            self.loading = model_id
            self.last_error = None
        job = self._store.create_job("load", model_id)

        def work(job_id: str) -> None:
            previous = self._active()
            timings: dict[str, float] = {}
            try:
                # A model that is not cached is downloaded first, so the build never reaches the network.
                if model_id not in self.installed_ids():
                    started = time.perf_counter()
                    snapshot_download(repo_id=model_id, allow_patterns=ALLOW)
                    timings["download"] = time.perf_counter() - started
                    if self._cache is not None:
                        self._cache.delete("installed")
                started = time.perf_counter()
                self._release()
                timings["release"] = time.perf_counter() - started
                try:
                    started = time.perf_counter()
                    bundle = self._builder(
                        replace(self._settings, model_id=model_id, local_files_only=True)
                    )
                    timings["build"] = time.perf_counter() - started
                except Exception:
                    if previous:  # put the previous model back before reporting the failure
                        self._install(
                            self._builder(replace(self._settings, model_id=previous))
                        )
                    raise
                started = time.perf_counter()
                self._install(bundle)
                timings["install"] = time.perf_counter() - started
                self._store.set_state(
                    "last_switch",
                    json.dumps({"model_id": model_id, "finished": time.time(), **timings}),
                )
                log.info(
                    "switched to %s: %s",
                    model_id,
                    ", ".join(f"{name}={seconds:.2f}s" for name, seconds in timings.items()),
                )
                self._store.set_state("active_model", model_id)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self.loading = None
                self._finish()

        return self._run(job, work)
