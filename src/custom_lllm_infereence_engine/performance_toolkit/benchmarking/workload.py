"""Workload specification: prompts, arrival schedule, windows and SLOs.

A workload is fully described by its canonical JSON. ``fingerprint`` hashes that
description so two runs can be compared only when they measured the same thing.
"""

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field

from .slo import SLO


@dataclass(frozen=True)
class Arrival:
    mode: str = "closed"  # "closed" (fixed concurrency) or "open" (offered rate)
    concurrency: int = 1
    rate_rps: float = 0.0
    pattern: str = "constant"  # open loop only: "constant" or "poisson"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("closed", "open"):
            raise ValueError("mode must be closed or open")
        if self.mode == "closed" and self.concurrency < 1:
            raise ValueError("closed loop needs concurrency >= 1")
        if self.mode == "open" and self.rate_rps <= 0:
            raise ValueError("open loop needs a positive rate")
        if self.pattern not in ("constant", "poisson"):
            raise ValueError("pattern must be constant or poisson")

    def offsets(self, count: int) -> list[float]:
        """Scheduled arrival offsets in seconds, deterministic for a given seed."""
        if self.mode == "closed":
            return [0.0] * count
        if self.pattern == "constant":
            return [index / self.rate_rps for index in range(count)]
        rng = random.Random(self.seed)
        offsets, now = [], 0.0
        for _ in range(count):
            now += rng.expovariate(self.rate_rps)
            offsets.append(now)
        return offsets


@dataclass(frozen=True)
class Workload:
    name: str
    prompts: tuple[str, ...]
    max_tokens: int
    arrival: Arrival = field(default_factory=Arrival)
    warmup_seconds: float = 0.0
    steady_seconds: float = 0.0  # 0 means "until the last request finishes"
    slo: SLO = field(default_factory=SLO)
    seed: int = 0
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if not self.prompts:
            raise ValueError("a workload needs at least one prompt")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if self.warmup_seconds < 0 or self.steady_seconds < 0:
            raise ValueError("windows cannot be negative")

    def request_count(self) -> int:
        return len(self.prompts)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "prompts": list(self.prompts),
            "max_tokens": self.max_tokens,
            "arrival": asdict(self.arrival),
            "warmup_seconds": self.warmup_seconds,
            "steady_seconds": self.steady_seconds,
            "slo": self.slo.as_dict(),
            "seed": self.seed,
            "temperature": self.temperature,
        }

    def fingerprint(self) -> str:
        canonical = json.dumps(self.describe(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()
