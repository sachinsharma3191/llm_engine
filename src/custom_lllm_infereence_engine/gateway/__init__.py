"""Gateway in front of the model service. Forwards REST and SSE; loads no model."""

from .app import create_gateway

__all__ = ["create_gateway"]
