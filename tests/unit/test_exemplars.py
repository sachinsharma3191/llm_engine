"""Exemplars: captured per bucket, rendered only in OpenMetrics, and counter names follow it."""

from custom_lllm_infereence_engine.observability import Registry
from custom_lllm_infereence_engine.observability.traceids import trace_id_for


def _registry():
    registry = Registry()
    hist = registry.histogram("lat_seconds", "latency", (0.1, 1.0), ("outcome",))
    hist.observe(0.05, outcome="completed", exemplar={"trace_id": "abc"})
    hist.observe(0.5, outcome="completed")
    registry.counter("done_total", "done").inc()
    return registry


def test_text_exposition_carries_no_exemplars():
    text = _registry().render()
    assert "# {" not in text
    assert "# EOF" not in text


def test_openmetrics_attaches_the_exemplar_to_its_bucket():
    text = _registry().render(openmetrics=True)
    line = next(l for l in text.splitlines() if l.startswith('lat_seconds_bucket{outcome="completed",le="0.1"}'))
    assert '# {trace_id="abc"} 0.05' in line
    assert text.rstrip().endswith("# EOF")


def test_openmetrics_names_counter_families_without_the_total_suffix():
    text = _registry().render(openmetrics=True)
    assert "# TYPE done counter" in text
    assert "done_total 1" in text


def test_the_latest_exemplar_replaces_the_previous_one_in_its_bucket():
    registry = Registry()
    hist = registry.histogram("h", "h", (1.0,))
    hist.observe(0.2, exemplar={"trace_id": "first"})
    hist.observe(0.3, exemplar={"trace_id": "second"})
    assert '{trace_id="second"}' in registry.render(openmetrics=True)
    assert "first" not in registry.render(openmetrics=True)


def test_trace_ids_are_stable_valid_hex():
    value = trace_id_for("cmpl-1")
    assert value == trace_id_for("cmpl-1")
    assert len(value) == 32 and int(value, 16) != 0
