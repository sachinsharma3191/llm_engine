"""Colocated-in-process orchestration: prefill, transfer, decode, and cleanup on every path."""

from dataclasses import dataclass

from custom_lllm_infereence_engine.engine.runtime.request import InferenceRequest

from ..decode.worker import DecodeOutcome, DecodeWorker
from ..kv_transport.loopback import TransportError
from ..prefill.worker import PrefillWorker
from .leases import HandoffCoordinator, LeaseExpired


@dataclass(frozen=True)
class PipelineOutcome:
    request_id: str
    outcome: DecodeOutcome | None
    error: str | None


class DisaggregatedPipeline:

    def __init__(
        self,
        prefill: PrefillWorker,
        decode: DecodeWorker,
        transport,
        coordinator: HandoffCoordinator,
    ) -> None:
        self._prefill = prefill
        self._decode = decode
        self._transport = transport
        self._coordinator = coordinator

    def run(
        self, request: InferenceRequest, *, seed: int | None = None
    ) -> PipelineOutcome:
        rid = request.request_id
        self._coordinator.grant(rid)
        try:
            packet, finished = self._prefill.prefill(request, seed=seed)
        except Exception as exc:  # noqa: BLE001 - prefill failed before any handoff
            self._coordinator.release(rid)
            self._prefill.release(rid)
            return PipelineOutcome(rid, None, f"prefill failed: {exc}")

        try:
            ack = self._transport.send(packet)
        except TransportError as exc:
            return self._abandon(rid, f"transfer failed: {exc}")
        if ack["status"] not in ("ok", "duplicate"):
            return self._abandon(rid, f"decode rejected handoff: {ack['detail']}")

        try:
            self._coordinator.claim(rid)
        except LeaseExpired as exc:
            return self._abandon(rid, str(exc))
        self._coordinator.transfer(rid)
        self._prefill.release(rid)
        outcome = self._decode.run(rid)
        self._coordinator.record_terminal(rid)
        return PipelineOutcome(rid, outcome, outcome.error)

    def cancel(self, request_id: str) -> None:
        """Cancel wherever ownership currently sits. Both sides end with nothing held."""
        self._prefill.release(request_id)
        self._decode.cancel(request_id)
        self._coordinator.release(request_id)

    def _abandon(self, rid: str, error: str) -> PipelineOutcome:
        self._prefill.release(rid)
        self._decode.cancel(rid)
        self._coordinator.release(rid)
        return PipelineOutcome(rid, None, error)
