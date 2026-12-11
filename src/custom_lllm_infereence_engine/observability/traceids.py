"""One trace ID per request, derived from its request ID.

Metrics exemplars and OpenTelemetry spans both use this, so a latency point in Grafana
links to the same trace in Jaeger. No SDK is needed to compute it.
"""

import hashlib


def trace_id_for(request_id: str) -> str:
    """32 lowercase hex characters, never all zero (which OpenTelemetry treats as invalid)."""
    digest = hashlib.sha256(request_id.encode()).hexdigest()[:32]
    return digest if digest != "0" * 32 else "1" + digest[1:]
