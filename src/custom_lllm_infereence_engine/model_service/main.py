"""Process entry point for the model service: ``uvicorn custom_lllm_infereence_engine.model_service.main:app``.

The model service owns the engine: the weights, the KV cache, the scheduler, and
model downloads and switching. It is configured by ``ENGINE_*`` variables, the
same as the serving app it wraps. Clients reach it through the gateway.
"""

from custom_lllm_infereence_engine.serving.main import app

__all__ = ["app"]
