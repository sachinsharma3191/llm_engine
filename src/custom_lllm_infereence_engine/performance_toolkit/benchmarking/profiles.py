"""Named benchmark profiles. ``smoke`` runs anywhere offline. ``release`` needs evidence."""

from dataclasses import dataclass

from .gates import Limit
from .slo import SLO
from .workload import Arrival, Workload

PROMPTS = (
    "hello there",
    "a longer prompt that spans more tokens for the prefill chunks",
    "short",
    "medium sized request text",
    "the quick brown fox",
    "benchmark prompt number six",
)


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    requires_baseline: bool
    min_repeats: int
    limits: tuple[Limit, ...]
    workloads: tuple[Workload, ...]
    parity_prompts: tuple[str, ...]
    parity_new_tokens: int = 6


SMOKE = Profile(
    name="smoke",
    description="Offline correctness and accounting on the tiny model. No performance gate.",
    requires_baseline=False,
    min_repeats=1,
    limits=(),
    workloads=(
        Workload(
            name="closed-smoke",
            prompts=PROMPTS,
            max_tokens=6,
            arrival=Arrival(mode="closed", concurrency=2),
            slo=SLO(ttft_ms=60_000, e2e_ms=120_000),
        ),
        Workload(
            name="open-smoke",
            prompts=PROMPTS,
            max_tokens=4,
            arrival=Arrival(mode="open", rate_rps=50.0, pattern="poisson", seed=7),
            slo=SLO(ttft_ms=60_000),
        ),
    ),
    parity_prompts=PROMPTS[:3],
)

RELEASE = Profile(
    name="release",
    description="Matched-hardware performance against a baseline. Needs a real checkpoint.",
    requires_baseline=True,
    min_repeats=3,
    limits=(
        Limit(workload="closed-release", metric="ttft.p95", max_relative=1.15),
        Limit(
            workload="closed-release",
            metric="generated_tokens_per_s",
            min_relative=0.90,
        ),
    ),
    workloads=(
        Workload(
            name="closed-release",
            prompts=PROMPTS * 8,
            max_tokens=32,
            arrival=Arrival(mode="closed", concurrency=4),
            warmup_seconds=0.0,
            steady_seconds=0.0,
            slo=SLO(ttft_ms=2000, tpot_ms=200),
        ),
    ),
    parity_prompts=PROMPTS[:3],
    parity_new_tokens=8,
)

PROFILES = {profile.name: profile for profile in (SMOKE, RELEASE)}
