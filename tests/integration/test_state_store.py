"""The job store behaves the same on SQLite and on a real Postgres server.

Postgres cases run when ENGINE_TEST_POSTGRES_URL is set, for example:
    docker run -d --name engine-pg -e POSTGRES_PASSWORD=test -e POSTGRES_DB=engine -p 55432:5432 postgres:17-alpine
    ENGINE_TEST_POSTGRES_URL=postgresql://postgres:test@localhost:55432/engine pytest tests/integration/test_state_store.py
"""

import os
import uuid

import pytest

from custom_lllm_infereence_engine.model_service.store import PostgresJobStore, SqliteJobStore, open_store

PG_URL = os.environ.get("ENGINE_TEST_POSTGRES_URL")


def make_store(kind, tmp_path):
    if kind == "sqlite":
        return SqliteJobStore(str(tmp_path / "state.sqlite3"))
    if not PG_URL:
        pytest.skip("set ENGINE_TEST_POSTGRES_URL to run the Postgres cases")
    store = PostgresJobStore(PG_URL)
    return store


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    instance = make_store(request.param, tmp_path)
    yield instance
    if hasattr(instance, "close"):
        instance.close()


def test_a_job_round_trips_and_updates(store):
    job = store.create_job("download", f"owner/{uuid.uuid4().hex[:8]}")
    assert store.get_job(job["id"])["status"] == "running"
    store.update_job(job["id"], status="done", progress=1.0, finished=123.0)
    stored = store.get_job(job["id"])
    assert stored["status"] == "done" and stored["progress"] == 1.0


def test_unknown_fields_are_ignored_not_written(store):
    job = store.create_job("load", "owner/x")
    store.update_job(job["id"], status="failed", kind="hacked")
    assert store.get_job(job["id"])["kind"] == "load"


def test_state_upserts(store):
    key = f"k-{uuid.uuid4().hex[:6]}"
    store.set_state(key, "one")
    store.set_state(key, "two")
    assert store.get_state(key) == "two"
    assert store.get_state(f"missing-{key}") is None


def test_running_jobs_are_marked_interrupted_on_restart(store):
    job = store.create_job("download", "owner/restart")
    assert store.mark_interrupted() >= 1
    stored = store.get_job(job["id"])
    assert stored["status"] == "failed" and "restart" in stored["error"]


def test_sqlite_state_survives_reopening(tmp_path):
    path = str(tmp_path / "durable.sqlite3")
    first = SqliteJobStore(path)
    job = first.create_job("download", "owner/durable")
    first.set_state("active_model", "owner/durable")
    second = SqliteJobStore(path)
    assert second.get_job(job["id"])["model_id"] == "owner/durable"
    assert second.get_state("active_model") == "owner/durable"


def test_open_store_chooses_the_backend_by_location(tmp_path):
    assert isinstance(open_store(str(tmp_path / "a.sqlite3")), SqliteJobStore)
    assert isinstance(open_store(":memory:"), SqliteJobStore)
    if PG_URL:
        pg = open_store(PG_URL)
        assert isinstance(pg, PostgresJobStore)
        pg.close()


def test_same_device_ignores_a_missing_index():
    from custom_lllm_infereence_engine.engine.device_util import same_device

    assert same_device("mps", "mps:0")
    assert same_device("cuda:0", "cuda")
    assert not same_device("cuda:1", "cuda:0")
    assert not same_device("cpu", "mps")
