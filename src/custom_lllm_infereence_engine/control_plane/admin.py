"""Thin operator API over a ReliableService. Framework-agnostic on purpose."""

from custom_lllm_infereence_engine.reliability.service import ReliableService


class ControlPlane:

    def __init__(self, service: ReliableService) -> None:
        self._service = service

    def status(self) -> dict:
        health = self._service.health()
        return {**health, "terminals": dict(self._service.terminals.by_reason)}

    def drain(self) -> dict:
        return self._service.drain()

    def resume(self) -> None:
        self._service.resume()

    def metrics(self) -> str:
        return self._service.registry.render()
