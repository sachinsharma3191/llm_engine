"""Config overrides, monitoring smoke and deployment wiring. No live model needed."""

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from custom_lllm_infereence_engine.serving import ServingSettings
from custom_lllm_infereence_engine.serving.app import create_app
from tests.e2e.conftest import ROOT, Backend

DEPLOY = ROOT / "deployment"


class TestConfigOverrides:

    def test_environment_overrides_reach_the_settings(self, monkeypatch):
        monkeypatch.setenv("ENGINE_MAX_WAITING", "7")
        monkeypatch.setenv("ENGINE_DEADLINE_SECONDS", "15.5")
        monkeypatch.setenv("ENGINE_ADMIN_TOKEN", "t")
        settings = ServingSettings.from_env()
        assert settings.max_waiting == 7
        assert settings.default_deadline_seconds == 15.5
        assert settings.admin_token == "t"

    def test_invalid_overrides_fail_at_startup(self, monkeypatch):
        monkeypatch.setenv("ENGINE_DTYPE", "int4")
        with pytest.raises(ValueError, match="dtype"):
            ServingSettings.from_env()

    def test_the_default_builder_is_used_without_an_override(self, monkeypatch):
        from custom_lllm_infereence_engine.serving.main import load_builder
        from custom_lllm_infereence_engine.serving.builder import build_default_bundle

        assert load_builder(None) is build_default_bundle
        with pytest.raises(ValueError):
            load_builder("no-colon-here")


@pytest.fixture(scope="module")
def running():
    server = Backend()
    try:
        server.wait_until("/health/ready", 200)
        with server.client() as http:
            http.post(
                "/v1/completions", json={"prompt": "metrics warm-up", "max_tokens": 2}
            )
        yield server
    finally:
        server.stop()


class TestMonitoringSmoke:

    def test_every_metric_named_in_an_alert_is_exported(self, running):
        rules = yaml.safe_load((DEPLOY / "monitoring" / "alerts.yml").read_text())
        names = set()
        for group in rules["groups"]:
            for rule in group["rules"]:
                names.update(re.findall(r"engine_[a-z_]+", rule["expr"]))
        exposition = running.client().get("/metrics").text
        for name in names:
            # Histograms are exported as name_bucket, name_count and name_sum under one HELP line.
            base = re.sub(r"_(bucket|count|sum)$", "", name)
            assert (
                f"# HELP {base} " in exposition
            ), f"alert references missing metric {name}"

    def test_prometheus_scrapes_the_backend_metrics_path(self):
        config = yaml.safe_load((DEPLOY / "monitoring" / "prometheus.yml").read_text())
        job = next(j for j in config["scrape_configs"] if j["job_name"] == "engine")
        assert job["metrics_path"] == "/metrics"
        assert job["static_configs"][0]["targets"] == ["backend:8000"]


class TestDeploymentWiring:

    def test_kubernetes_probes_point_at_routes_the_app_serves(self):
        app = create_app(
            ServingSettings(),
            builder=lambda settings: (_ for _ in ()).throw(RuntimeError("unused")),
        )
        served = {route.path for route in app.routes}
        manifest = yaml.safe_load_all(
            (DEPLOY / "kubernetes" / "backend.yaml").read_text()
        )
        deployment = next(
            doc for doc in manifest if doc and doc.get("kind") == "Deployment"
        )
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        for probe in ("readinessProbe", "livenessProbe", "startupProbe"):
            assert container[probe]["httpGet"]["path"] in served
        assert (
            deployment["spec"]["template"]["spec"]["terminationGracePeriodSeconds"] > 30
        )

    def test_no_secret_is_baked_into_an_image_definition(self):
        for dockerfile in (DEPLOY / "docker").glob("*.Dockerfile"):
            text = dockerfile.read_text()
            assert not re.search(
                r"^ENV .*(TOKEN|KEY|SECRET|PASSWORD)", text, re.MULTILINE
            ), dockerfile.name
            assert "COPY .env" not in text and "ADD .env" not in text
        ignore = (ROOT / ".dockerignore").read_text().splitlines()
        assert ".env" in ignore and "!.env.example" in ignore

    def test_the_env_example_has_placeholders_only(self):
        text = (DEPLOY / "docker" / ".env.example").read_text()
        assert "replace-me" in text

    def test_compose_splits_the_gateway_from_the_model_service(self):
        compose = yaml.safe_load((DEPLOY / "docker" / "compose.yaml").read_text())
        assert (
            compose["services"]["frontend"]["depends_on"]["backend"]["condition"]
            == "service_healthy"
        )
        assert set(compose["volumes"]) == {"hf-cache", "state-db-data", "engine-reports"}
        assert "model-service" in compose["services"]
        assert compose["services"]["backend"]["depends_on"]["model-service"]["condition"] == "service_healthy"

    def test_the_public_entry_point_is_nginx_and_streams_without_buffering(self):
        compose = yaml.safe_load((DEPLOY / "docker" / "compose.yaml").read_text())
        assert compose["services"]["backend"]["image"].startswith("nginx:")
        template = (DEPLOY / "docker" / "gateway" / "default.conf.template").read_text()
        # Tokens must reach the browser as they are produced: no response buffering.
        assert "proxy_buffering off;" in template
        assert "proxy_request_buffering off;" in template
        assert "proxy_http_version 1.1;" in template
        # A down model service answers at once with the console's error shape.
        assert "error_page 502 503 504 = @unreachable;" in template
        assert "model-service" in compose["services"]["backend"]["environment"]["MODEL_UPSTREAM"]

    def test_compose_file_is_valid_when_docker_is_available(self):
        try:
            result = subprocess.run(
                [
                    "docker",
                    "compose",
                    "-f",
                    str(DEPLOY / "docker" / "compose.yaml"),
                    "config",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except FileNotFoundError:
            pytest.skip("docker is not installed")
        if result.returncode != 0 and "Cannot connect" in result.stderr:
            pytest.skip("docker daemon is not running")
        assert result.returncode == 0, result.stderr
