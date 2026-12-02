"""Admission limits: how many requests may run, wait and produce tokens at once."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AdmissionPolicy:
    max_active_sequences: int = 8
    max_waiting: int = 64
    max_tokens_per_step: int = 256
    prefill_chunk_size: int = 128

    def __post_init__(self) -> None:
        for name in (
            "max_active_sequences",
            "max_waiting",
            "max_tokens_per_step",
            "prefill_chunk_size",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def can_admit(self, active_count: int) -> bool:
        return active_count < self.max_active_sequences
