"""Reliable front for the scheduler: deadlines, drain, restart, retries and metrics.

The service is the only caller of the scheduler, so it owns every request
from submission to one terminal event. A deadline turns a request into a
``TIMEOUT`` outcome and releases its KV blocks. Drain stops new work and runs
the existing work to completion or to a drain deadline. A restart cancels
in-flight work and releases every block before the new scheduler accepts
anything.
"""

import dataclasses
import sys
import time
from dataclasses import dataclass, field

try:  # POSIX only; the process gauges are simply absent elsewhere.
    import resource
except ImportError:  # pragma: no cover
    resource = None

from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import InferenceRequest
from custom_lllm_infereence_engine.engine.scheduler import (
    FinishEvent,
    QueueFullError,
    TokenEvent,
)
from custom_lllm_infereence_engine.observability.traceids import trace_id_for
from custom_lllm_infereence_engine.observability import EventLog, Registry

from .breaker import BreakerConfig, BreakerState, CircuitBreaker
from .health import HealthState, liveness, readiness
from .retry import RetryPolicy
from .slo import SLOAccounting, SLOPolicy, classify_http


class NotAcceptingError(RuntimeError):
    """The service is draining, stopped or starting and is not taking new requests."""


class BreakerOpenError(NotAcceptingError):
    """The circuit breaker is open after repeated engine failures. Retry after the cooldown."""


@dataclass(frozen=True)
class ServiceConfig:
    default_deadline_seconds: float | None = None
    stall_seconds: float = 30.0
    drain_timeout_seconds: float = 30.0
    max_attempts: int = 2
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    slo: SLOPolicy = field(default_factory=SLOPolicy)


@dataclass
class _Tracked:
    request: InferenceRequest
    seed: int | None
    deadline_at: float | None
    submitted_at: float
    attempt: int = 1
    admitted_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    tokens: int = 0


@dataclass
class TerminalCounts:
    by_reason: dict[str, int] = field(default_factory=dict)

    def add(self, reason: str) -> None:
        self.by_reason[reason] = self.by_reason.get(reason, 0) + 1


class ReliableService:

    LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 30.0)
    TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
    TPOT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
    QUEUE_BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 30.0)
    ITL_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
    FINISH_BUCKETS = (0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5)

    def __init__(
        self,
        scheduler,
        *,
        clock,
        config: ServiceConfig | None = None,
        registry: Registry | None = None,
        log: EventLog | None = None,
        retry: RetryPolicy | None = None,
        trace_sink=None,
    ) -> None:
        self._scheduler = scheduler
        self._trace_sink = trace_sink
        self._clock = clock
        self._config = config or ServiceConfig()
        self._retry = retry or RetryPolicy(self._config.max_attempts)
        self._log = log or EventLog()
        self._state = HealthState.STARTING
        self._tracked: dict[str, _Tracked] = {}
        self._terminal: set[str] = set()
        self._last_progress = clock()
        self._drain_started: float | None = None
        self._outbox: list = []
        self.terminals = TerminalCounts()
        self.registry = registry or Registry()
        self._requests = self.registry.counter(
            "engine_requests_total", "Requests by terminal outcome", ("outcome",)
        )
        self._rejected = self.registry.counter(
            "engine_rejected_total", "Requests refused at submission", ("reason",)
        )
        self._errors = self.registry.counter(
            "engine_errors_total", "Failures by kind", ("kind",)
        )
        self._retries = self.registry.counter(
            "engine_retries_total", "Retries of transient failures", ("reason",)
        )
        self._queue_depth = self.registry.gauge(
            "engine_queue_depth", "Requests waiting for admission"
        )
        self._active = self.registry.gauge(
            "engine_active_requests", "Requests holding KV state"
        )
        self._kv_active = self.registry.gauge(
            "engine_kv_blocks_active", "KV blocks pinned by live sequences"
        )
        self._kv_cached = self.registry.gauge(
            "engine_kv_blocks_cached", "Reclaimable prefix-cache blocks"
        )
        self._prefix_hits = self.registry.gauge(
            "engine_kv_prefix_block_hits",
            "Prefix-cache block hits since start (the KV manager's cumulative count)",
        )
        self._latency = self.registry.histogram(
            "engine_request_seconds",
            "End-to-end request latency",
            self.LATENCY_BUCKETS,
            ("outcome",),
        )
        self._ttft = self.registry.histogram(
            "engine_ttft_seconds",
            "Time from submission to the first generated token",
            self.TTFT_BUCKETS,
        )
        self._tpot = self.registry.histogram(
            "engine_tpot_seconds",
            "Mean time per output token after the first, for completed requests",
            self.TPOT_BUCKETS,
        )
        # Engine-observed timing. Observation point: the moment ``step`` returns to the
        # service, which is the earliest the service can see a token. Clock: the injected
        # service clock, so every duration here is a difference of one clock's readings.
        self._queue_delay = self.registry.histogram(
            "engine_queue_delay_seconds",
            "Submission to admission into the running batch",
            self.QUEUE_BUCKETS,
        )
        self._itl = self.registry.histogram(
            "engine_itl_seconds",
            "Gap between consecutive generated tokens as observed by the service",
            self.ITL_BUCKETS,
        )
        self._finish_gap = self.registry.histogram(
            "engine_finish_after_last_token_seconds",
            "Last generated token to terminal event, for completed requests",
            self.FINISH_BUCKETS,
        )
        self._generated = self.registry.counter(
            "engine_generated_tokens_total", "Generated tokens emitted by the engine"
        )
        self._prompt_tokens = self.registry.counter(
            "engine_prompt_tokens_total",
            "Prompt tokens of requests that reached a terminal outcome, any outcome",
        )
        self._good = self.registry.counter(
            "engine_good_requests_total",
            "Completed requests within the latency objective (goodput numerator)",
        )
        self._http = self.registry.counter(
            "engine_http_outcomes_total",
            "Client-visible responses by SLI class and reason",
            ("sli", "reason"),
        )
        self._proc_cpu = self.registry.gauge(
            "engine_process_cpu_seconds", "User plus system CPU time of this process"
        )
        self._proc_rss = self.registry.gauge(
            "engine_process_peak_rss_bytes", "Peak resident set size of this process"
        )
        self.slo = SLOAccounting(self._config.slo)
        self._breaker_state = self.registry.gauge(
            "engine_breaker_state",
            "1 for the current circuit breaker state, 0 for the others",
            ("state",),
        )
        self._breaker_transitions = self.registry.counter(
            "engine_breaker_transitions_total",
            "Circuit breaker transitions by the state entered",
            ("state",),
        )
        self._breaker = CircuitBreaker(
            clock,
            self._config.breaker,
            on_transition=self._on_breaker_transition,
        )
        self._set_breaker_gauge()

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------

    @property
    def state(self) -> HealthState:
        return self._state

    def submit(
        self,
        request: InferenceRequest,
        *,
        seed: int | None = None,
        deadline_seconds: float | None = None,
    ) -> None:
        if self._state is not HealthState.READY:
            self._rejected.inc(reason="not_accepting")
            self.slo.record_outcome("rejected")
            raise NotAcceptingError(f"service is {self._state.value}")
        if not self._breaker.allow():
            self._rejected.inc(reason="breaker_open")
            self.slo.record_outcome("rejected")
            raise BreakerOpenError("engine breaker is open after repeated failures")
        try:
            self._scheduler.submit(request, seed=seed)
        except QueueFullError:
            self._breaker.record_neutral()
            self._rejected.inc(reason="queue_full")
            self.slo.record_outcome("rejected")
            raise
        except (ValueError, TypeError):
            self._breaker.record_neutral()
            self._rejected.inc(reason="invalid")
            raise
        now = self._clock()
        budget = (
            deadline_seconds
            if deadline_seconds is not None
            else self._config.default_deadline_seconds
        )
        self._tracked[request.request_id] = _Tracked(
            request=request,
            seed=seed,
            deadline_at=None if budget is None else now + budget,
            submitted_at=now,
        )
        self._log.event(
            "accepted", request_id=request.request_id, prompt=request.prompt
        )
        self._refresh_gauges()

    def cancel(self, request_id: str) -> bool:
        if not self._scheduler.cancel(request_id):
            return False
        self._finalize(request_id, FinishReason.CANCELLED)
        return True

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------

    def step(self) -> list:
        """Run one scheduler iteration. Returns token events, then every terminal event."""
        now = self._clock()
        self._expire_deadlines(now)
        # Admission happens inside the scheduler step. Stamping it at the start of the step
        # ends the queue wait before prefill, so prefill is not counted as queueing.
        step_started = self._clock()
        events = list(self._scheduler.step())
        self._last_progress = self._clock()
        self._observe_admissions(step_started)
        for event in events:
            if isinstance(event, FinishEvent):
                self._on_finish(event)
            elif isinstance(event, TokenEvent):
                self._on_token(event.request_id)
        self._refresh_gauges()
        return [
            event for event in events if not isinstance(event, FinishEvent)
        ] + self.drain_events()

    def has_work(self) -> bool:
        return self._scheduler.has_work()

    def system_stats(self) -> dict:
        """Cache, memory and scheduling counters for benchmark and operator reports."""
        scheduler = self._scheduler
        stats = scheduler.stats
        batches = stats.batch_sizes
        return {
            "kv": scheduler._kv.stats(),
            "scheduler": {
                "steps": stats.steps,
                "admitted": stats.admitted,
                "preemptions": stats.preemptions,
                "rejected": stats.rejected,
                "failed": stats.failed,
                "batch_size_mean": (sum(batches) / len(batches)) if batches else None,
                "batch_size_max": max(batches) if batches else None,
                "tokens_generated": stats.tokens_generated,
            },
        }

    def result(self, request_id: str):
        """The terminal result for a request, or None while it is still in flight."""
        return self._scheduler.results.get(request_id)

    def drain_events(self) -> list:
        """Terminal events produced outside ``step`` (cancel, deadline, drain, restart), in order."""
        events, self._outbox = self._outbox, []
        return events

    def run_until_idle(self, max_steps: int = 100_000) -> None:
        for _ in range(max_steps):
            if not self._scheduler.has_work():
                return
            self.step()
        raise RuntimeError("service did not reach idle within the step budget")

    def _on_finish(self, event: FinishEvent) -> None:
        rid = event.request_id
        result = self._scheduler.results[rid]
        if event.reason is FinishReason.FAILED:
            tracked = self._tracked.get(rid)
            emitted = len(result.generated_token_ids)
            if tracked and self._retry.should_retry(
                error=result.state.error,
                attempt=tracked.attempt,
                tokens_emitted=emitted,
            ):
                self._errors.inc(kind="transient")
                self._retries.inc(reason="retried")
                self._scheduler.forget(rid)
                tracked.attempt += 1
                self._scheduler.submit(tracked.request, seed=tracked.seed)
                self._log.event("retry", request_id=rid, attempt=tracked.attempt)
                return
            self._errors.inc(kind="permanent")
        self._terminate(rid, event.reason)

    def _observe_admissions(self, now: float) -> None:
        for rid, tracked in self._tracked.items():
            if tracked.admitted_at is None and self._scheduler.is_active(rid):
                tracked.admitted_at = now
                self._queue_delay.observe(now - tracked.submitted_at)

    def _on_token(self, rid: str) -> None:
        tracked = self._tracked.get(rid)
        if tracked is None:
            return
        now = self._clock()
        if tracked.first_token_at is None:
            tracked.first_token_at = now
            self._ttft.observe(
                now - tracked.submitted_at, exemplar={"trace_id": trace_id_for(rid)}
            )
        else:
            self._itl.observe(now - tracked.last_token_at)
        tracked.last_token_at = now
        tracked.tokens += 1
        self._generated.inc()

    def _expire_deadlines(self, now: float) -> None:
        for rid, tracked in list(self._tracked.items()):
            if (
                tracked.deadline_at is not None
                and now >= tracked.deadline_at
                and rid not in self._terminal
            ):
                self._scheduler.cancel(rid)
                self._finalize(rid, FinishReason.TIMEOUT)

    def _finalize(self, rid: str, reason: FinishReason) -> None:
        """Replace the scheduler's cancelled result with the real reason, then record it."""
        result = self._scheduler.results.get(rid)
        if result is not None and result.finish_reason is not reason:
            self._scheduler.results[rid] = dataclasses.replace(
                result, finish_reason=reason
            )
        self._terminate(rid, reason)

    def _emit_trace(self, rid, outcome, reason, tracked, now, latency) -> None:
        """Hand one terminal record to the trace sink. A sink error never reaches the request."""
        result = self._scheduler.results.get(rid)
        first, last = tracked.first_token_at, tracked.last_token_at
        record = {
            "request_id": rid,
            "outcome": outcome,
            "finish_reason": reason.value,
            # Wall-clock end time, so exported traces line up with other systems.
            "finished_at": time.time(),
            "latency_seconds": latency,
            "queue_delay_seconds": (
                None if tracked.admitted_at is None
                else tracked.admitted_at - tracked.submitted_at
            ),
            "ttft_seconds": None if first is None else first - tracked.submitted_at,
            "tpot_seconds": (
                (last - first) / (tracked.tokens - 1)
                if first is not None and last is not None and tracked.tokens > 1
                else None
            ),
            "prompt_tokens": None if result is None else len(result.prompt_token_ids),
            "generated_tokens": (
                tracked.tokens if result is None else len(result.generated_token_ids)
            ),
        }
        try:
            self._trace_sink(record)
        except Exception:  # noqa: BLE001 - tracing must never affect the request path
            self._log.event("trace_sink_error", request_id=rid)

    def _terminate(self, rid: str, reason: FinishReason) -> None:
        if rid in self._terminal:
            raise RuntimeError(f"second terminal event for {rid}")
        self._terminal.add(rid)
        self._outbox.append(FinishEvent(rid, reason))
        tracked = self._tracked.pop(rid, None)
        outcome = {
            FinishReason.EOS: "completed",
            FinishReason.LENGTH: "completed",
            FinishReason.CANCELLED: "cancelled",
            FinishReason.TIMEOUT: "timeout",
            FinishReason.FAILED: "failed",
        }[reason]
        self._requests.inc(outcome=outcome)
        self.terminals.add(reason.value)
        result = self._scheduler.results.get(rid)
        if result is not None:
            # Counted once per request at its terminal event, whatever the outcome.
            self._prompt_tokens.inc(len(result.prompt_token_ids))
        if outcome == "failed":
            self._breaker.record_failure()
        elif outcome == "completed":
            self._breaker.record_success()
        else:
            self._breaker.record_neutral()
        now = self._clock()
        latency = None if tracked is None else now - tracked.submitted_at
        if tracked is not None:
            self._latency.observe(
                latency, outcome=outcome, exemplar={"trace_id": trace_id_for(rid)}
            )
            if outcome == "completed" and tracked.last_token_at is not None:
                # TPOT spans first to last token; the finish event comes later and is
                # reported separately so teardown cannot inflate the per-token time.
                self._finish_gap.observe(now - tracked.last_token_at)
                if tracked.tokens > 1:
                    self._tpot.observe(
                        (tracked.last_token_at - tracked.first_token_at)
                        / (tracked.tokens - 1)
                    )
        if self._trace_sink is not None and tracked is not None:
            self._emit_trace(rid, outcome, reason, tracked, now, latency)
        self.slo.record_outcome(outcome, latency)
        if outcome == "completed" and latency is not None:
            if latency <= self._config.slo.latency_threshold_seconds:
                self._good.inc()
        self._log.event(
            "terminal", request_id=rid, reason=reason.value, outcome=outcome
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def drain(self) -> dict:
        """Stop accepting work and run what is in flight. Remaining work is cancelled at the deadline."""
        self._state = HealthState.DRAINING
        self._drain_started = self._clock()
        self._log.event("drain_started", in_flight=len(self._tracked))
        # Events produced while draining must still reach their streams, so they are
        # collected and put back in the outbox for the runtime to dispatch.
        collected: list = []
        while self._scheduler.has_work():
            if (
                self._clock() - self._drain_started
                >= self._config.drain_timeout_seconds
            ):
                for rid in list(self._tracked):
                    if self._scheduler.cancel(rid):
                        self._finalize(rid, FinishReason.TIMEOUT)
                break
            collected.extend(self.step())
        collected.extend(self.drain_events())
        self._outbox[:0] = collected
        self._state = HealthState.STOPPED
        self._refresh_gauges()
        self._log.event("drain_finished")
        return {"state": self._state.value, "in_flight": len(self._tracked)}

    def resume(self) -> None:
        if self._state is HealthState.DRAINING:
            raise RuntimeError("cannot resume while draining")
        self._state = HealthState.READY

    def restart(self, scheduler) -> None:
        """Cancel everything in flight, release its blocks, and start on a fresh scheduler."""
        for rid in list(self._tracked):
            if self._scheduler.cancel(rid):
                self._finalize(rid, FinishReason.CANCELLED)
        self._scheduler = scheduler
        self._tracked.clear()
        self._state = HealthState.READY
        self._last_progress = self._clock()
        self._log.event("restarted")

    def start(self) -> None:
        if self._state is HealthState.STARTING:
            self._state = HealthState.READY

    # ------------------------------------------------------------------
    # Health and gauges
    # ------------------------------------------------------------------

    def health(self) -> dict:
        ready, reasons = readiness(
            self._state,
            queue_depth=self._scheduler.queue_depth(),
            max_waiting=self._scheduler._policy.max_waiting,
        )
        live, live_reason = liveness(
            has_work=self._scheduler.has_work(),
            last_progress=self._last_progress,
            now=self._clock(),
            stall_seconds=self._config.stall_seconds,
        )
        breaker = self._breaker.state
        if breaker is BreakerState.OPEN:
            ready = False
            reasons = [*reasons, "breaker_open"]
        return {
            "state": self._state.value,
            "ready": ready,
            "reasons": reasons,
            "live": live,
            "live_reason": live_reason,
            "breaker": breaker.value,
        }

    @property
    def breaker_state(self) -> BreakerState:
        return self._breaker.state

    def queue_depth(self) -> int:
        """Requests waiting for admission. Read on the runtime thread only."""
        return self._scheduler.queue_depth()

    def active_requests(self) -> int:
        """Admitted requests that have not reached a terminal event."""
        return len(self._tracked) - self._scheduler.queue_depth()

    def _on_breaker_transition(self, state: BreakerState) -> None:
        self._breaker_transitions.inc(state=state.value)
        self._set_breaker_gauge()
        self._log.event("breaker_transition", state=state.value)

    def _set_breaker_gauge(self) -> None:
        for state in BreakerState:
            self._breaker_state.set(
                1.0 if state is self._breaker.state else 0.0, state=state.value
            )

    def record_http(self, reason: str) -> None:
        """Count one client-visible response. Called by the API layer for every response."""
        self._http.inc(sli=classify_http(reason), reason=reason)
        self.slo.record_http(reason)

    def refresh_process_gauges(self) -> None:
        """Sample process CPU and peak RSS. Called at scrape time, not on the request path."""
        if resource is None:  # pragma: no cover
            return
        usage = resource.getrusage(resource.RUSAGE_SELF)
        self._proc_cpu.set(usage.ru_utime + usage.ru_stime)
        # ru_maxrss is bytes on macOS and kilobytes elsewhere.
        scale = 1 if sys.platform == "darwin" else 1024
        self._proc_rss.set(usage.ru_maxrss * scale)

    def _refresh_gauges(self) -> None:
        kv = self._scheduler._kv.allocator.counts()
        self._queue_depth.set(self._scheduler.queue_depth())
        self._active.set(self.active_requests())
        self._kv_active.set(kv["active"])
        self._kv_cached.set(kv["cached"])
        self._prefix_hits.set(self._scheduler._kv.stats()["prefix_block_hits"])
