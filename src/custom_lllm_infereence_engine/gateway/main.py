"""Process entry point: ``uvicorn custom_lllm_infereence_engine.gateway.main:app``.

``ENGINE_MODEL_SERVICE_URL`` names the model service. Defaults to the local port.
``ENGINE_REPORTS_DIR`` is where the gateway's history file goes (empty disables it), and
``ENGINE_REPORT_SAMPLE_SECONDS`` sets how often a sample is written (0 disables it).
"""

import os

from .app import create_gateway

app = create_gateway(
    os.environ.get("ENGINE_MODEL_SERVICE_URL", "http://127.0.0.1:8001"),
    reports_dir=os.environ.get("ENGINE_REPORTS_DIR", "var/reports") or None,
    sample_seconds=float(os.environ.get("ENGINE_REPORT_SAMPLE_SECONDS", "10")),
)
