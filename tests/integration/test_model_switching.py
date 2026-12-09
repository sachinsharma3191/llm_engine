"""Model catalog, downloads and in-place switching, against fake builders and a fake cache."""

import time

import pytest
from fastapi.testclient import TestClient

from custom_lllm_infereence_engine.serving import create_app
from custom_lllm_infereence_engine.serving import models as models_module
from tests.integration.test_serving_api import make_builder, settings, wait_until_ready
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from tests.fixtures.tiny_lm import write_byte_tokenizer

TOKEN = "admin-test-token"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return TokenizerManager(
        TokenizerConfig(
            str(write_byte_tokenizer(tmp_path_factory.mktemp("switch_tok"))),
            local_files_only=True,
        )
    )


@pytest.fixture(autouse=True)
def no_network_downloads(monkeypatch):
    """Switches to uncached models download first; tests stub the download so nothing reaches the Hub."""
    monkeypatch.setattr(models_module, "snapshot_download", lambda **kwargs: "/stubbed")


@pytest.fixture
def client(tokenizer, monkeypatch):
    monkeypatch.setattr(
        models_module.ModelManager, "installed_ids", lambda self: {"tiny/model"}
    )
    app = create_app(settings(admin_token=TOKEN), builder=make_builder(tokenizer))
    with TestClient(app) as test_client:
        wait_until_ready(test_client)
        yield test_client


def wait_job(client, job_id, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/admin/models/jobs/{job_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def auth():
    return {"x-admin-token": TOKEN}


class TestCatalog:

    def test_catalog_marks_installed_and_active_models(self, client):
        body = client.get("/v1/catalog").json()
        assert body["active"] == "tiny/model"
        names = {row["id"]: row for row in body["models"]}
        assert "Qwen/Qwen2.5-0.5B-Instruct" in names
        assert names["Qwen/Qwen2.5-0.5B-Instruct"]["installed"] is False

    def test_invalid_model_ids_are_refused(self, client):
        for bad in ["", "../etc/passwd", "a b", "x" * 200]:
            response = client.post(
                "/admin/models/download", json={"model_id": bad}, headers=auth()
            )
            assert response.status_code == 400, bad


class TestAdminProtection:

    def test_download_and_load_need_the_admin_token(self, client):
        assert (
            client.post("/admin/models/download", json={"model_id": "a/b"}).status_code
            == 401
        )
        assert (
            client.post("/admin/models/load", json={"model_id": "a/b"}).status_code
            == 401
        )

    def test_job_status_is_readable_without_a_token(self, client):
        assert client.get("/admin/models/jobs/does-not-exist").status_code == 404


class TestDownloads:

    def test_a_download_runs_as_a_job_and_reports_done(self, client, monkeypatch):
        calls = []
        monkeypatch.setattr(
            models_module,
            "snapshot_download",
            lambda **kwargs: calls.append(kwargs["repo_id"]) or "/fake/path",
        )
        response = client.post(
            "/admin/models/download",
            json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct"},
            headers=auth(),
        )
        assert response.status_code == 202
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "done" and job["kind"] == "download"
        assert calls == ["Qwen/Qwen2.5-0.5B-Instruct"]

    def test_a_failed_download_reports_the_error(self, client, monkeypatch):
        def boom(**kwargs):
            raise OSError("network unreachable")

        monkeypatch.setattr(models_module, "snapshot_download", boom)
        job_id = client.post(
            "/admin/models/download", json={"model_id": "a/b"}, headers=auth()
        ).json()["job_id"]
        job = wait_job(client, job_id)
        assert job["status"] == "failed" and "network unreachable" in job["error"]


class TestSwitching:

    def test_loading_another_model_swaps_the_engine(self, client, tokenizer):
        response = client.post(
            "/admin/models/load", json={"model_id": "other/model"}, headers=auth()
        )
        assert response.status_code == 202
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "done", job
        assert client.get("/v1/catalog").json()["active"] == "other/model"
        assert client.get("/v1/models").json()["data"][0]["id"] == "other/model"
        completion = client.post(
            "/v1/completions", json={"prompt": "after switch", "max_tokens": 2}
        )
        assert completion.status_code == 200

    def test_a_failed_load_keeps_the_previous_model(self, tokenizer, monkeypatch):
        monkeypatch.setattr(
            models_module.ModelManager, "installed_ids", lambda self: set()
        )
        good = make_builder(tokenizer)

        def builder(cfg):
            if cfg.model_id == "broken/model":
                raise RuntimeError("checkpoint is corrupt")
            return good(cfg)

        app = create_app(settings(admin_token=TOKEN), builder=builder)
        with TestClient(app) as test_client:
            wait_until_ready(test_client)
            job_id = test_client.post(
                "/admin/models/load", json={"model_id": "broken/model"}, headers=auth()
            ).json()["job_id"]
            job = wait_job(test_client, job_id)
            assert job["status"] == "failed" and "checkpoint is corrupt" in job["error"]
            body = test_client.get("/v1/catalog").json()
            assert body["active"] == "tiny/model"
            assert "checkpoint is corrupt" in (body["last_error"] or "")
            assert (
                test_client.post(
                    "/v1/completions", json={"prompt": "still up", "max_tokens": 2}
                ).status_code
                == 200
            )


class TestLiveDownloadProgress:

    def test_a_running_download_is_visible_in_the_catalog_with_bytes(self, client, monkeypatch):
        listed = "Qwen/Qwen2.5-0.5B-Instruct"
        monkeypatch.setattr(models_module, "blob_bytes", lambda model_id: 500 if model_id == listed else 0)
        manager = client.app.state.engine["manager"]
        job = manager._store.create_job("download", listed)
        try:
            row = next(m for m in client.get("/v1/catalog").json()["models"] if m["id"] == listed)
            assert row["download"]["downloaded_bytes"] == 500
            assert row["download"]["progress"] is None  # total unknown: bytes only, no fake percentage
        finally:
            manager._store.update_job(job["id"], status="done", finished=time.time())

    def test_blob_bytes_counts_partial_files(self, tmp_path, monkeypatch):
        blobs = tmp_path / "models--owner--big" / "blobs"
        blobs.mkdir(parents=True)
        (blobs / "done").write_bytes(b"x" * 100)
        (blobs / "partial.incomplete").write_bytes(b"x" * 250)
        monkeypatch.setattr(models_module, "HF_HUB_CACHE", str(tmp_path))
        assert models_module.blob_bytes("owner/big") == 350


class TestDelete:

    def fake_cache(self, monkeypatch, repo_id, freed=1234):
        class Revision:
            commit_hash = "abc123"

        class Repo:
            def __init__(self):
                self.repo_id = repo_id
                self.repo_type = "model"
                self.revisions = [Revision()]

        class Strategy:
            expected_freed_size = freed
            executed = False

            def execute(self):
                Strategy.executed = True

        class Info:
            repos = [Repo()]

            def delete_revisions(self, *hashes):
                assert hashes == ("abc123",)
                return Strategy()

        monkeypatch.setattr(models_module, "scan_cache_dir", lambda: Info())
        return Strategy

    def test_delete_frees_a_cached_model_and_reports_bytes(self, client, monkeypatch):
        strategy = self.fake_cache(monkeypatch, "Qwen/Qwen2.5-1.5B-Instruct", freed=3_000)
        response = client.post(
            "/admin/models/delete", json={"model_id": "Qwen/Qwen2.5-1.5B-Instruct"}, headers=auth()
        )
        assert response.status_code == 200
        assert response.json() == {"model_id": "Qwen/Qwen2.5-1.5B-Instruct", "freed_bytes": 3_000}
        assert strategy.executed

    def test_the_active_model_cannot_be_deleted(self, client, monkeypatch):
        self.fake_cache(monkeypatch, "tiny/model")
        response = client.post("/admin/models/delete", json={"model_id": "tiny/model"}, headers=auth())
        assert response.status_code == 409
        assert "active" in response.json()["error"]["message"]

    def test_a_model_not_in_the_cache_is_reported(self, client, monkeypatch):
        self.fake_cache(monkeypatch, "other/one")
        response = client.post("/admin/models/delete", json={"model_id": "owner/absent"}, headers=auth())
        assert response.status_code == 404

    def test_delete_needs_the_admin_token(self, client):
        assert client.post("/admin/models/delete", json={"model_id": "a/b"}).status_code == 401


class TestStatus:

    def test_status_reports_services_disk_and_recent_jobs(self, client):
        body = client.get("/v1/status").json()
        assert body["active"] == "tiny/model"
        assert body["state_db"]["backend"] == "sqlite" and body["state_db"]["reachable"] is True
        assert body["cache"] == {"enabled": False, "reachable": False}
        assert body["disk"] is None or body["disk"]["total_bytes"] > 0
        assert isinstance(body["recent_jobs"], list)

    def test_a_completed_switch_shows_its_phase_timings(self, client):
        job_id = client.post("/admin/models/load", json={"model_id": "other/status-model"}, headers=auth()).json()["job_id"]
        wait_job(client, job_id)
        last = client.get("/v1/status").json()["last_switch"]
        assert last["model_id"] == "other/status-model"
        assert {"release", "build", "install"} <= set(last)
        jobs = client.get("/v1/status").json()["recent_jobs"]
        assert any(job["kind"] == "load" and job["model_id"] == "other/status-model" for job in jobs)
