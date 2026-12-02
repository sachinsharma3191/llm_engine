"""Scheduler configuration and emitted events."""

from dataclasses import dataclass

from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason


@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_id: int


@dataclass(frozen=True)
class FinishEvent:
    request_id: str
    reason: FinishReason


StepEvent = TokenEvent | FinishEvent
