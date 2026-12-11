"""Continuous batching: one iteration admits, plans, runs, samples and retires.

Single owner: the scheduler owns every request from ``submit`` until a terminal
state. Only ``step`` advances a request's KV state, and only ``step`` or
``cancel`` releases it.

An iteration is:

1. admit waiting requests while there is room, reusing cached prompt prefixes;
2. plan the step's tokens with ``plan_step`` (decodes, then prefill chunks);
3. prepare each planned row's KV, preempting the newest unplanned row on
   pressure; a row that cannot fit even alone fails;
4. run one batched forward and commit the new KV;
5. sample for every row whose pending tokens are now consumed, then finish or
   continue it.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.device_util import same_device
from custom_lllm_infereence_engine.engine.memory import KVCacheManager, OutOfBlocks
from custom_lllm_infereence_engine.engine.scheduler.observer import SchedulerObserver
from custom_lllm_infereence_engine.engine.runtime.engine import (
    FinishReason,
    GenerationResult,
)
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    RequestState,
    RequestStatus,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.sampling import (
    make_generator,
    select_next_token,
    validate_sampling,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    ContextBudget,
    TokenizerManager,
    encode_prompt,
)

from .admission import AdmissionPolicy
from .batching import run_batch
from .chunked_prefill import PlanRow, plan_step
from .preemption import choose_victim
from .queue import QueueFullError, WaitingQueue
from .scheduler import FinishEvent, StepEvent, TokenEvent


@dataclass
class _Row:
    state: RequestState
    params: SamplingParams
    generator: torch.Generator | None
    tokens: list[int]
    kv_len: int
    arrival: int
    prepared: bool = False

    @property
    def request_id(self) -> str:
        return self.state.request.request_id

    @property
    def pending(self) -> int:
        return len(self.tokens) - self.kv_len


# Recent batch and token counts kept for summaries (mean and max over the window).
STATS_WINDOW = 4096


@dataclass
class SchedulerStats:
    submitted: int = 0
    rejected: int = 0
    admitted: int = 0
    preemptions: int = 0
    steps: int = 0
    tokens_generated: int = 0
    completed: int = 0
    cancelled: int = 0
    failed: int = 0
    # Recent windows only: an unbounded list grows with every step of a long-running server.
    batch_sizes: deque[int] = field(default_factory=lambda: deque(maxlen=STATS_WINDOW))
    step_tokens: deque[int] = field(default_factory=lambda: deque(maxlen=STATS_WINDOW))


class ContinuousBatchingScheduler:

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: TokenizerManager,
        kv: KVCacheManager,
        *,
        policy: AdmissionPolicy | None = None,
        context_limit: int | None = None,
        clock: Callable[[], float] = perf_counter,
        observer: SchedulerObserver | None = None,
    ) -> None:
        if not isinstance(tokenizer, TokenizerManager):
            raise TypeError("tokenizer must be a TokenizerManager")
        if not same_device(kv.device, next(model.parameters()).device):
            raise ValueError("KV cache and model must share a device")
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._kv = kv
        self._policy = policy or AdmissionPolicy()
        limit = context_limit or getattr(model.config, "max_position_embeddings", None)
        if limit is None:
            raise ValueError("context_limit is required when the model reports none")
        self._budget = ContextBudget(model_context_limit=limit)
        self._stop_ids = tokenizer.special_token_info.eos_token_ids
        self._clock = clock
        self._observer = observer or SchedulerObserver()
        self._queue: WaitingQueue[_Row] = WaitingQueue(self._policy.max_waiting)
        self._active: dict[str, _Row] = {}
        self._known: set[str] = set()
        self._arrivals = 0
        self.results: dict[str, GenerationResult] = {}
        self.stats = SchedulerStats()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, request: InferenceRequest, *, seed: int | None = None) -> None:
        """Accept a request into the waiting queue, or raise if it cannot be accepted."""
        if request.request_id in self._known:
            raise ValueError(f"Duplicate request ID {request.request_id!r}")
        validate_sampling(request.sampling_params)
        generator = make_generator(seed)
        started = perf_counter()
        prompt = encode_prompt(self._tokenizer, request.prompt, budget=self._budget)
        self._observer.tokenized(perf_counter() - started, len(prompt.input_ids))
        self._budget.validate(
            len(prompt.input_ids), request.sampling_params.max_new_tokens
        )
        self.stats.submitted += 1
        if len(self._queue) >= self._policy.max_waiting:
            self.stats.rejected += 1
            raise QueueFullError(f"Waiting queue is full ({self._policy.max_waiting})")
        state = RequestState(request=request)
        state.prompt_token_ids = list(prompt.input_ids)
        self._known.add(request.request_id)
        self._arrivals += 1
        self._queue.push(
            _Row(
                state=state,
                params=request.sampling_params,
                generator=generator,
                tokens=list(prompt.input_ids),
                kv_len=0,
                arrival=self._arrivals,
            )
        )

    def cancel(self, request_id: str) -> bool:
        """Cancel a waiting, prefilling, decoding or preempted request."""
        row = self._active.pop(request_id, None)
        if row is None:
            row = self._queue.remove(lambda item: item.request_id == request_id)
        if row is None:
            return False
        if self._kv.has_sequence(request_id):
            self._kv.release(request_id)
        row.state.cancel()
        self._finish(row, FinishReason.CANCELLED)
        return True

    def is_active(self, request_id: str) -> bool:
        return request_id in self._active

    def is_waiting(self, request_id: str) -> bool:
        return any(row.request_id == request_id for row in self._queue)

    def queue_depth(self) -> int:
        return len(self._queue)

    def forget(self, request_id: str) -> None:
        """Drop a terminal request's record so the same ID can be submitted again (retry)."""
        if request_id in self._active or self.is_waiting(request_id):
            raise ValueError(f"{request_id} is still in flight")
        self.results.pop(request_id, None)
        self._known.discard(request_id)

    def has_work(self) -> bool:
        return bool(self._active) or len(self._queue) > 0

    def run_until_idle(self, max_steps: int = 100_000) -> list[StepEvent]:
        events: list[StepEvent] = []
        for _ in range(max_steps):
            if not self.has_work():
                return events
            events.extend(self.step())
        raise RuntimeError("Scheduler did not reach idle within the step budget")

    # ------------------------------------------------------------------
    # One iteration
    # ------------------------------------------------------------------

    def step(self) -> list[StepEvent]:
        events: list[StepEvent] = []
        self.stats.steps += 1
        self._admit()
        if not self._active:
            return events

        rows = list(self._active.values())
        planned = plan_step(
            [
                PlanRow(index=i, arrival=row.arrival, pending=row.pending)
                for i, row in enumerate(rows)
            ],
            token_budget=self._policy.max_tokens_per_step,
            chunk_size=self._policy.prefill_chunk_size,
        )
        ready: list[tuple[_Row, int]] = []
        for index, count in planned:
            row = rows[index]
            if row.request_id not in self._active:
                continue  # preempted while preparing an earlier row in this step
            if self._prepare_or_preempt(row, count, events):
                ready.append((row, count))
        if not ready:
            for row in rows:
                row.prepared = False
            return events

        batch = [
            (row.request_id, row.tokens[row.kv_len : row.kv_len + count])
            for row, count in ready
        ]
        for row, _ in ready:
            if row.state.prefill_start_time is None:
                row.state.prefill_start_time = perf_counter()
        prefill_tokens = sum(
            count for row, count in ready if not row.state.generated_token_ids
        )
        decode_tokens = sum(count for _, count in ready) - prefill_tokens
        forward_started = perf_counter()
        try:
            logits = run_batch(self._model, self._kv, batch)
        except Exception as exc:  # noqa: BLE001 - fail the rows in this batch only
            for row, _ in ready:
                row.prepared = False
                self._fail(row, f"{type(exc).__name__}: {exc}", events)
            return events

        self._observer.forward(
            seconds=perf_counter() - forward_started,
            rows=len(ready),
            prefill_tokens=prefill_tokens,
            decode_tokens=decode_tokens,
        )
        self.stats.batch_sizes.append(len(ready))
        self.stats.step_tokens.append(sum(count for _, count in ready))
        for (row, count), row_logits in zip(ready, logits):
            row.prepared = False
            row.kv_len += count
            if row.pending == 0:
                self._sample(row, row_logits, events)
        return events

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _admit(self) -> None:
        while len(self._queue) and self._policy.can_admit(len(self._active)):
            row = self._queue.pop()
            full = row.tokens
            try:
                cached = self._kv.open(row.request_id, full)
            except OutOfBlocks:
                self._queue.push_front(row)
                return
            row.kv_len = cached
            if row.state.status is RequestStatus.WAITING:
                row.state.scheduled_timestamp = self._clock()
            row.state.transition_to(RequestStatus.PREFILLING)
            self._active[row.request_id] = row
            self.stats.admitted += 1

    def _prepare_or_preempt(
        self, row: _Row, count: int, events: list[StepEvent]
    ) -> bool:
        """Prepare ``row`` for ``count`` tokens. Returns False if the row was preempted or failed."""
        while True:
            try:
                self._kv.prepare(row.request_id, count)
                row.prepared = True
                return True
            except OutOfBlocks:
                candidates = [
                    other
                    for other in self._active.values()
                    if other is not row and not other.prepared
                ]
                victim = choose_victim(candidates, admitted_order=lambda r: r.arrival)
                if victim is not None:
                    self._preempt(victim)
                    continue
                if len(self._active) <= 1 and not any(
                    other.prepared for other in self._active.values()
                ):
                    self._fail(row, "KV cache is too small for this request", events)
                else:
                    self._preempt(row)
                return False

    def _preempt(self, row: _Row) -> None:
        self._observer.preempted()
        self._kv.release(row.request_id)
        del self._active[row.request_id]
        row.kv_len = 0
        row.prepared = False
        row.state.transition_to(RequestStatus.PREEMPTED)
        row.state.transition_to(RequestStatus.WAITING)
        self._queue.push_front(row)
        self.stats.preemptions += 1

    def _sample(self, row: _Row, logits: torch.Tensor, events: list[StepEvent]) -> None:
        token = select_next_token(logits, row.params, row.generator)
        row.state.append_token(token)
        row.tokens.append(token)
        self.stats.tokens_generated += 1
        events.append(TokenEvent(row.request_id, token))
        if row.state.status is RequestStatus.PREFILLING:
            row.state.prefill_end_time = perf_counter()
            row.state.transition_to(RequestStatus.DECODING)

        if token in self._stop_ids:
            self._complete(row, FinishReason.EOS, events)
        elif len(row.state.generated_token_ids) >= row.params.max_new_tokens:
            self._complete(row, FinishReason.LENGTH, events)

    def _complete(
        self, row: _Row, reason: FinishReason, events: list[StepEvent]
    ) -> None:
        self._kv.release(row.request_id)
        del self._active[row.request_id]
        row.state.mark_completed()
        self.stats.completed += 1
        self._finish(row, reason)
        events.append(FinishEvent(row.request_id, reason))

    def _fail(
        self, row: _Row, message: str, events: list[StepEvent] | None = None
    ) -> None:
        if self._kv.has_sequence(row.request_id):
            self._kv.release(row.request_id)
        self._active.pop(row.request_id, None)
        row.state.mark_failed(message)
        self.stats.failed += 1
        self._finish(row, FinishReason.FAILED)
        if events is not None:
            events.append(FinishEvent(row.request_id, FinishReason.FAILED))

    def _finish(self, row: _Row, reason: FinishReason) -> None:
        if reason is FinishReason.CANCELLED:
            self.stats.cancelled += 1
        generated = tuple(row.state.generated_token_ids)
        visible = generated
        if reason is FinishReason.EOS and visible and visible[-1] in self._stop_ids:
            visible = visible[:-1]
        self.results[row.request_id] = GenerationResult(
            request_id=row.request_id,
            finish_reason=reason,
            prompt_token_ids=tuple(row.state.prompt_token_ids),
            generated_token_ids=generated,
            text=self._tokenizer.decode(visible, skip_special_tokens=True),
            state=row.state,
        )
