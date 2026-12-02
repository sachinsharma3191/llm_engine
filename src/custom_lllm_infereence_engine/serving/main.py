"""Process entry point: ``uvicorn custom_lllm_infereence_engine.serving.main:app``.

Configuration comes from ``ENGINE_*`` environment variables. ``ENGINE_BUILDER``
optionally names ``module:function`` to replace the checkpoint loader, which is
how the offline harness runs the full stack without a model download.
"""

import importlib
import logging
import os

from .app import create_app
from .builder import build_default_bundle
from .settings import ServingSettings


def load_builder(spec: str | None):
    if not spec:
        return build_default_bundle
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ValueError("ENGINE_BUILDER must look like module:function")
    return getattr(importlib.import_module(module_name), attribute)


# Route the engine's own INFO lines (switch phase timings, cache warnings) to the container log.
logging.basicConfig(
    level=os.environ.get("ENGINE_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("custom_lllm_infereence_engine").setLevel(
    os.environ.get("ENGINE_LOG_LEVEL", "INFO")
)

app = create_app(
    ServingSettings.from_env(), builder=load_builder(os.environ.get("ENGINE_BUILDER"))
)
