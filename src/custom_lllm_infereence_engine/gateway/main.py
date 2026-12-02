"""Process entry point: ``uvicorn custom_lllm_infereence_engine.gateway.main:app``.

``ENGINE_MODEL_SERVICE_URL`` names the model service. Defaults to the local port.
"""

import os

from .app import create_gateway

app = create_gateway(
    os.environ.get("ENGINE_MODEL_SERVICE_URL", "http://127.0.0.1:8001")
)
