"""Model service: owns the engine, the model downloads and the persisted job state.

Runs as its own process. The gateway talks to it over HTTP only.
"""
