"""Load-test specs: limits, unknown fields and the runner's state on disk."""

import time

import pytest

from custom_lllm_infereence_engine.performance_toolkit.benchmarking.metrics import compute
from custom_lllm_infereence_engine.performance_toolkit.benchmarking.slo import SLO
from custom_lllm_infereence_engine.performance_toolkit.loadtest import (
    MAX_REQUESTS,
    LoadTestError,
    LoadTestSpec,
)
from custom_lllm_infereence_engine.serving.loadtests import LoadTestBusy, LoadTestRunner


def test_a_default_spec_is_valid():
    assert LoadTestSpec().requests == 20


@pytest.mark.parametrize(
    "bad",
    [
        {"requests": 0},
        {"requests": MAX_REQUESTS + 1},
        {"concurrency": 0},
        {"concurrency": 1000},
        {"mode": "open", "rate_rps": 0},
        {"mode": "open", "rate_rps": 500},
        {"max_tokens": 10_000},
        {"prompt": "   "},
        {"mode": "sideways"},
        {"warmup_seconds": -1},
        {"ttft_ms": 0},
    ],
)
def test_out_of_range_values_are_refused(bad):
    with pytest.raises(LoadTestError):
        LoadTestSpec.from_dict(bad)


def test_unknown_fields_are_refused_rather_than_ignored():
    with pytest.raises(LoadTestError, match="unknown fields"):
        LoadTestSpec.from_dict({"requests": 3, "target": "http://elsewhere"})


def _fake_report(spec, target):
    result = compute([], start=0.0, warmup_seconds=0.0, steady_seconds=1.0, slo=SLO())
    return {
        "schema_version": 1, "name": spec.name, "started_at": "now", "elapsed_s": 1.0,
        "target": target, "spec": {"mode": spec.mode, "requests": spec.requests, "max_tokens": spec.max_tokens},
        "failures": {}, "result": result,
    }


def _wait(runner, run_id, states=("completed", "failed")):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = runner.status(run_id)
        if status and status["state"] in states:
            return status
        time.sleep(0.01)
    raise AssertionError("run did not finish")


def test_a_run_is_recorded_on_disk_and_readable_by_id(tmp_path):
    runner = LoadTestRunner(tmp_path, "http://engine", execute=_fake_report)
    created = runner.start({"name": "smoke", "requests": 2})
    status = _wait(runner, created["id"])
    assert status["state"] == "completed"
    assert status["report"]["name"] == "smoke"
    assert (tmp_path / created["id"] / "summary.md").exists()
    assert "# Load test: smoke" in runner.summary(created["id"])


def test_a_second_run_is_refused_while_one_is_going(tmp_path):
    import threading

    gate = threading.Event()

    def slow(spec, target):
        gate.wait(5)
        return _fake_report(spec, target)

    runner = LoadTestRunner(tmp_path, "http://engine", execute=slow)
    first = runner.start({"requests": 1})
    with pytest.raises(LoadTestBusy):
        runner.start({"requests": 1})
    gate.set()
    _wait(runner, first["id"])


def test_a_failed_run_records_the_error_not_a_traceback(tmp_path):
    def boom(spec, target):
        raise ConnectionError("engine unreachable")

    runner = LoadTestRunner(tmp_path, "http://engine", execute=boom)
    created = runner.start({"requests": 1})
    status = _wait(runner, created["id"])
    assert status["state"] == "failed"
    assert status["error"] == "ConnectionError: engine unreachable"


def test_a_run_left_running_by_a_restart_is_marked_interrupted(tmp_path):
    run_dir = tmp_path / "lt-0123456789abcdef"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text('{"id": "lt-0123456789abcdef", "state": "running", "created_at": "x"}')
    runner = LoadTestRunner(tmp_path, "http://engine", execute=_fake_report)
    assert runner.status("lt-0123456789abcdef")["state"] == "interrupted"


def test_run_ids_are_validated_before_touching_the_disk(tmp_path):
    runner = LoadTestRunner(tmp_path, "http://engine", execute=_fake_report)
    assert runner.status("../../etc") is None
    assert runner.summary("../x") is None
