"""OpenTelemetry request spans: one per terminal request, correlated by request id."""

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from custom_lllm_infereence_engine.observability.otel import RequestSpans


def _record(**overrides):
    base = {
        "request_id": "req-1",
        "outcome": "completed",
        "finish_reason": "eos",
        "finished_at": 1_700_000_100.0,
        "latency_seconds": 2.0,
        "queue_delay_seconds": 0.25,
        "ttft_seconds": 0.5,
        "tpot_seconds": 0.03,
        "prompt_tokens": 7,
        "generated_tokens": 12,
    }
    base.update(overrides)
    return base


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    return RequestSpans(exporter=exporter), exporter


def _flush(spans_pair):
    recorder, exporter = spans_pair
    recorder.flush()
    return exporter.get_finished_spans()


def test_a_request_becomes_one_span_with_its_measurements(spans):
    finished = _flush(spans) if spans[0].record(_record()) is None else None
    assert len(finished) == 1
    span = finished[0]
    assert span.name == "engine.request"
    assert span.attributes["engine.request_id"] == "req-1"
    assert span.attributes["engine.outcome"] == "completed"
    assert span.attributes["engine.prompt_tokens"] == 7
    assert span.attributes["engine.generated_tokens"] == 12
    assert span.attributes["engine.ttft_seconds"] == 0.5
    # The span covers the request: it starts latency seconds before it finished.
    assert span.end_time - span.start_time == pytest.approx(2.0 * 1e9)


def test_an_unmeasured_value_is_omitted_not_recorded_as_zero(spans):
    recorder, _ = spans
    recorder.record(_record(request_id="req-2", ttft_seconds=None, tpot_seconds=None))
    (span,) = _flush(spans)
    assert "engine.ttft_seconds" not in span.attributes
    assert "engine.tpot_seconds" not in span.attributes
    assert span.attributes["engine.request_id"] == "req-2"


def test_a_span_exporter_needs_an_endpoint_or_an_exporter():
    with pytest.raises(ValueError):
        RequestSpans()


def test_the_span_trace_id_matches_the_metrics_exemplar_trace_id(spans):
    from custom_lllm_infereence_engine.observability.traceids import trace_id_for

    recorder, _ = spans
    recorder.record(_record(request_id="req-7"))
    (span,) = _flush(spans)
    assert format(span.context.trace_id, "032x") == trace_id_for("req-7")
