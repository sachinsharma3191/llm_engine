"""Failure drill: a broken model artifact must be visible, not silently served."""

from tests.e2e.conftest import Backend


def test_a_failed_model_load_is_reported_by_readiness_and_refuses_work():
    server = Backend(
        builder="custom_lllm_infereence_engine.harness.tiny:build_failing_bundle"
    )
    try:
        ready = server.wait_until("/health/ready", 503).json()
        assert ready["ready"] is False
        assert any(
            "model artifacts are missing" in reason for reason in ready["reasons"]
        )
        with server.client() as http:
            refused = http.post("/v1/completions", json={"prompt": "x"})
            assert (
                refused.status_code == 503
                and refused.json()["error"]["type"] == "not_ready"
            )
            assert http.get("/health/live").status_code == 503
    finally:
        server.assert_graceful_exit(server.stop())
