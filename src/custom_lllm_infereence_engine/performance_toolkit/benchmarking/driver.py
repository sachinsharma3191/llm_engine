"""Load drivers. Both produce RequestRecords, so every metric is computed one way.

``InProcessDriver`` drives a ``ReliableService`` directly on this thread, which
keeps engine time, not HTTP time, in the measurement. ``HttpDriver`` streams real
SSE from a running server, which measures the client's view including the network.
"""

import asyncio
import json
import time
from collections import deque

import httpx

from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    FinishEvent,
    QueueFullError,
    TokenEvent,
)
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerManager

from .records import RequestRecord
from .workload import Workload

_REASON_TO_OUTCOME = {
    FinishReason.EOS: "completed",
    FinishReason.LENGTH: "completed",
    FinishReason.CANCELLED: "cancelled",
    FinishReason.TIMEOUT: "timeout",
    FinishReason.FAILED: "failed",
}
_HTTP_FINISH_TO_OUTCOME = {
    "stop": "completed",
    "length": "completed",
    "cancelled": "cancelled",
    "timeout": "timeout",
}


class InProcessDriver:

    def __init__(
        self,
        service,
        tokenizer: TokenizerManager,
        *,
        clock=time.perf_counter,
        budget_seconds: float = 900.0,
    ):
        self._service = service
        self._tokenizer = tokenizer
        self._clock = clock
        self._budget = budget_seconds

    def run(self, workload: Workload) -> tuple[float, list[RequestRecord]]:
        """Returns the run's start time and one record per request."""
        clock = self._clock
        count = workload.request_count()
        offsets = workload.arrival.offsets(count)
        closed = workload.arrival.mode == "closed"
        start = clock()
        records: dict[str, RequestRecord] = {}
        submitted_at: dict[str, float] = {}
        prompt_tokens: dict[str, int] = {}
        in_flight: set[str] = set()
        next_index = 0
        due = deque(range(count))

        def rid(index: int) -> str:
            return f"{workload.name}-{index:05d}"

        def submit(index: int, arrival: float) -> None:
            name = rid(index)
            tokens = len(self._tokenizer.encode(workload.prompts[index]).input_ids)
            prompt_tokens[name] = tokens
            request = InferenceRequest(
                prompt=workload.prompts[index],
                request_id=name,
                sampling_params=SamplingParams(
                    temperature=workload.temperature, max_new_tokens=workload.max_tokens
                ),
            )
            submitted_at[name] = clock()
            try:
                self._service.submit(request, seed=workload.seed + index)
            except QueueFullError:
                records[name] = RequestRecord(
                    name, arrival, "overloaded", tokens, finish=clock()
                )
                return
            records[name] = RequestRecord(name, arrival, "aborted", tokens)
            in_flight.add(name)

        while True:
            now = clock()
            if now - start > self._budget:
                break
            if closed:
                while (
                    next_index < count and len(in_flight) < workload.arrival.concurrency
                ):
                    submit(next_index, now)
                    next_index += 1
            else:
                while due and start + offsets[due[0]] <= now:
                    index = due.popleft()
                    submit(index, start + offsets[index])
            submitted_all = next_index >= count if closed else not due
            if submitted_all and not in_flight:
                break
            if self._service.has_work():
                for event in self._service.step():
                    self._observe(
                        event, records, in_flight, prompt_tokens, submitted_at, clock
                    )
            elif not closed and due:
                time.sleep(max(0.0, min(0.002, start + offsets[due[0]] - clock())))
        return start, [records[name] for name in sorted(records)]

    def _observe(
        self, event, records, in_flight, prompt_tokens, submitted_at, clock
    ) -> None:
        if isinstance(event, TokenEvent):
            records[event.request_id].token_times.append(clock())
            return
        if isinstance(event, FinishEvent):
            record = records[event.request_id]
            record.finish = clock()
            record.outcome = _REASON_TO_OUTCOME[event.reason]
            result = self._service.result(event.request_id)
            if result is not None:
                state = result.state
                if (
                    state.prefill_start_time is not None
                    and state.prefill_end_time is not None
                ):
                    record.prefill = state.prefill_end_time - state.prefill_start_time
                    record.decode = max(0.0, record.finish - state.prefill_end_time)
                if state.prefill_start_time is not None:
                    record.queue_wait = max(
                        0.0, state.prefill_start_time - submitted_at[event.request_id]
                    )
            in_flight.discard(event.request_id)


class HttpDriver:

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        clock=time.perf_counter,
        timeout_seconds: float = 900.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._clock = clock
        self._timeout = timeout_seconds

    def run(self, workload: Workload) -> tuple[float, list[RequestRecord]]:
        return asyncio.run(self._run(workload))

    async def _run(self, workload: Workload) -> tuple[float, list[RequestRecord]]:
        clock = self._clock
        count = workload.request_count()
        offsets = workload.arrival.offsets(count)
        start = clock()
        async with httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout
        ) as client:
            if workload.arrival.mode == "closed":
                queue: asyncio.Queue = asyncio.Queue()
                for index in range(count):
                    queue.put_nowait(index)
                results: dict[int, RequestRecord] = {}

                async def worker() -> None:
                    while not queue.empty():
                        index = queue.get_nowait()
                        results[index] = await self._one(
                            client, workload, index, clock()
                        )

                await asyncio.gather(
                    *(worker() for _ in range(workload.arrival.concurrency))
                )
                ordered = [results[index] for index in range(count)]
            else:
                tasks = []
                for index in range(count):
                    arrival = start + offsets[index]
                    delay = arrival - clock()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    tasks.append(
                        asyncio.create_task(self._one(client, workload, index, arrival))
                    )
                ordered = await asyncio.gather(*tasks)
        return start, list(ordered)

    async def _one(
        self, client: httpx.AsyncClient, workload: Workload, index: int, arrival: float
    ) -> RequestRecord:
        clock = self._clock
        name = f"{workload.name}-{index:05d}"
        record = RequestRecord(name, arrival, "aborted")
        body = {
            "prompt": workload.prompts[index],
            "max_tokens": workload.max_tokens,
            "temperature": workload.temperature,
            "seed": workload.seed + index,
            "stream": True,
        }
        if self._model:
            body["model"] = self._model
        try:
            async with client.stream("POST", "/v1/completions", json=body) as response:
                if response.status_code == 429:
                    record.outcome = "overloaded"
                    record.finish = clock()
                    return record
                if response.status_code != 200:
                    record.outcome = "failed"
                    record.finish = clock()
                    return record
                failed_event = False
                async for line in response.aiter_lines():
                    if line.startswith("event: error"):
                        failed_event = True
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    choice = json.loads(payload)["choices"][0]
                    if choice.get("text"):
                        record.token_times.append(clock())
                    if choice.get("finish_reason"):
                        record.outcome = _HTTP_FINISH_TO_OUTCOME.get(
                            choice["finish_reason"], "failed"
                        )
                if failed_event:
                    record.outcome = "failed"
        except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError):
            record.outcome = "aborted"
        record.finish = clock()
        return record
