"""OpenTelemetry spans for terminal requests, exported over OTLP/HTTP.

One span per request, built from the same terminal record the Langfuse exporter uses.
The span carries ``engine.request_id``, so it correlates with the Langfuse trace and
the logs. Spans are batched and exported on a background thread; a request never waits
for the exporter.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from custom_lllm_infereence_engine.observability.traceids import trace_id_for


class RequestSpans:
    """Emits one ``engine.request`` span per terminal request record."""

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        service_name: str = "custom-lllm-engine",
        exporter: SpanExporter | None = None,
    ) -> None:
        if exporter is None:
            if not endpoint:
                raise ValueError("an OTLP endpoint or an exporter is required")
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
        self._provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self._provider.add_span_processor(BatchSpanProcessor(exporter))
        self._tracer = self._provider.get_tracer("custom_lllm_infereence_engine")

    def record(self, record: dict[str, Any]) -> None:
        finished_ns = int(record["finished_at"] * 1_000_000_000)
        latency = record.get("latency_seconds") or 0.0
        # The trace ID is derived from the request ID, so the metrics exemplar for this
        # request links to the same trace in Jaeger.
        parent = NonRecordingSpan(
            SpanContext(
                trace_id=int(trace_id_for(record["request_id"]), 16),
                span_id=otel_trace.get_current_span().get_span_context().span_id or 1,
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        )
        span = self._tracer.start_span(
            "engine.request",
            context=otel_trace.set_span_in_context(parent),
            start_time=finished_ns - int(latency * 1_000_000_000),
        )
        attributes = {
            "engine.request_id": record["request_id"],
            "engine.outcome": record["outcome"],
            "engine.finish_reason": record["finish_reason"],
            "engine.prompt_tokens": record["prompt_tokens"],
            "engine.generated_tokens": record["generated_tokens"],
            "engine.queue_delay_seconds": record["queue_delay_seconds"],
            "engine.ttft_seconds": record["ttft_seconds"],
            "engine.tpot_seconds": record["tpot_seconds"],
            "engine.latency_seconds": record["latency_seconds"],
        }
        for key, value in attributes.items():
            # An unmeasured value is omitted, never recorded as zero.
            if value is not None:
                span.set_attribute(key, value)
        span.end(end_time=finished_ns)

    def flush(self) -> None:
        self._provider.force_flush()

    def close(self) -> None:
        self._provider.shutdown()
