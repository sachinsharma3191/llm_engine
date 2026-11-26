from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
from typing import ClassVar
from uuid import uuid4


class RequestStatus(str, Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    PREEMPTED = "preempted"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 128


@dataclass(frozen=True)
class InferenceRequest:
    prompt: str

    sampling_params: SamplingParams = field(default_factory=SamplingParams)

    request_id: str = field(default_factory=lambda: str(uuid4()))

    arrival_time: float = field(default_factory=perf_counter)


allowed_transitions = {
    RequestStatus.WAITING: {
        RequestStatus.PREFILLING,
        RequestStatus.FAILED,
        RequestStatus.CANCELLED,
    },
    RequestStatus.PREFILLING: {
        RequestStatus.DECODING,
        RequestStatus.COMPLETED,
        RequestStatus.PREEMPTED,
        RequestStatus.FAILED,
        RequestStatus.CANCELLED,
    },
    RequestStatus.DECODING: {
        RequestStatus.PREEMPTED,
        RequestStatus.COMPLETED,
        RequestStatus.FAILED,
        RequestStatus.CANCELLED,
    },
    RequestStatus.PREEMPTED: {
        RequestStatus.WAITING,
        RequestStatus.FAILED,
        RequestStatus.CANCELLED,
    },
}


@dataclass
class RequestState:
    request: InferenceRequest

    status: RequestStatus = RequestStatus.WAITING

    prompt_token_ids: list[int] = field(default_factory=list)

    generated_token_ids: list[int] = field(default_factory=list)

    terminal_states: ClassVar[frozenset[RequestStatus]] = frozenset(
        {
            RequestStatus.COMPLETED,
            RequestStatus.FAILED,
            RequestStatus.CANCELLED,
        }
    )

    valid_append_token_states: ClassVar[frozenset[RequestStatus]] = frozenset(
        {
            RequestStatus.DECODING,
            RequestStatus.PREFILLING,
        }
    )

    # Lifecycle timestamps (seconds, monotonic clock)

    scheduled_timestamp: float | None = None

    prefill_start_time: float | None = None

    prefill_end_time: float | None = None

    first_token_time: float | None = None

    token_timestamps: list[float] = field(default_factory=list)

    completion_time: float | None = None

    error: str | None = None

    # ----------------------------------------
    # State management
    # ----------------------------------------

    def transition_to(self, status: RequestStatus) -> None:

        if self.is_terminal():
            raise ValueError(f"Cannot transition from terminal state " f"{self.status}")

        if status not in allowed_transitions.get(self.status, set()):
            raise ValueError(f"Invalid transition: " f"{self.status} -> {status}")

        self.status = status

        if self.is_terminal():
            self.completion_time = perf_counter()

    # ----------------------------------------
    # Token generation
    # ----------------------------------------

    def append_token(self, token_id: int) -> None:

        if self.status not in self.valid_append_token_states:
            raise ValueError(f"Cannot append token in state {self.status}")

        current_time = perf_counter()

        self.generated_token_ids.append(token_id)
        self.token_timestamps.append(current_time)

        if self.first_token_time is None:
            self.first_token_time = current_time

    # ----------------------------------------
    # Terminal lifecycle operations
    # ----------------------------------------

    def mark_completed(self) -> None:
        self.transition_to(RequestStatus.COMPLETED)

    def mark_failed(self, error: str) -> None:
        self.transition_to(RequestStatus.FAILED)
        self.error = error

    def cancel(self) -> None:

        if self.is_terminal():
            return

        self.transition_to(RequestStatus.CANCELLED)

    # ----------------------------------------
    # Performance metrics
    # ----------------------------------------

    def get_ttft(self) -> float | None:

        if self.first_token_time is None:
            return None

        return self.first_token_time - self.request.arrival_time

    def get_tpot(self) -> float | None:

        size = len(self.token_timestamps)

        if size < 2:
            return None

        return (self.token_timestamps[-1] - self.token_timestamps[0]) / (size - 1)

    def get_itl(self) -> list[float]:

        itl = []
        size = len(self.token_timestamps)

        for i in range(size - 1):
            diff = self.token_timestamps[i + 1] - self.token_timestamps[i]

            itl.append(diff)

        return itl

    def get_e2e_latency(self) -> float | None:

        if not self.is_terminal():
            return None

        if self.completion_time is None:
            return None

        return self.completion_time - self.request.arrival_time

    def is_terminal(self) -> bool:
        return self.status in self.terminal_states
