"""The engine runs on one owner thread. HTTP handlers talk to it through commands.

Everything that touches the scheduler runs on the runtime thread, so the
scheduler and KV cache need no locks. Token and terminal events are handed
back to the event loop with ``call_soon_threadsafe``.
"""

import asyncio
import concurrent.futures
import queue
import threading
from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.scheduler import FinishEvent, TokenEvent
from custom_lllm_infereence_engine.engine.tokenizer import (
    IncrementalDecoder,
    TokenizerManager,
)
from custom_lllm_infereence_engine.reliability import ReliableService


@dataclass
class ServiceBundle:
    """Everything the runtime needs. Built once at startup."""

    service: ReliableService
    tokenizer: TokenizerManager
    model_id: str
    device: str
    dtype: str


class Stream:
    """Per-request channel from the runtime thread to one HTTP handler."""

    def __init__(
        self, loop: asyncio.AbstractEventLoop, decoder, stop_ids: frozenset[int]
    ) -> None:
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.decoder = decoder
        self.stop_ids = stop_ids
        self.finished = False

    def post(self, item) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, item)


class EngineRuntime:

    def __init__(self, bundle: ServiceBundle) -> None:
        self._bundle = bundle
        self._service = bundle.service
        self._tokenizer = bundle.tokenizer
        self._stop_ids = bundle.tokenizer.special_token_info.eos_token_ids
        self._commands: queue.Queue = queue.Queue()
        self._streams: dict[str, Stream] = {}
        self._stopping = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="engine-runtime", daemon=True
        )
        self._thread.start()

    @property
    def bundle(self) -> ServiceBundle:
        return self._bundle

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def call(self, fn) -> concurrent.futures.Future:
        """Run ``fn()`` on the runtime thread and return a future for its result."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._commands.put((fn, future))
        return future

    async def submit(self, request, *, seed, deadline_seconds, loop) -> Stream:
        """Admit a request and return its stream. Raises the service's errors unchanged."""

        def admit():
            self._service.submit(request, seed=seed, deadline_seconds=deadline_seconds)
            stream = Stream(loop, IncrementalDecoder(self._tokenizer), self._stop_ids)
            self._streams[request.request_id] = stream
            return stream

        return await asyncio.wrap_future(self.call(admit))

    async def cancel(self, request_id: str) -> bool:
        return await asyncio.wrap_future(
            self.call(lambda: self._service.cancel(request_id))
        )

    def cancel_nowait(self, request_id: str) -> None:
        """Queue a cancel without waiting for it. Safe to call from a closing generator."""
        self.call(lambda: self._service.cancel(request_id))

    def stop(self) -> None:
        self._stopping.set()
        self._thread.join(timeout=10.0)

    def _loop(self) -> None:
        while not self._stopping.is_set():
            self._run_commands(block=not self._service._scheduler.has_work())
            if self._service._scheduler.has_work():
                self._dispatch(self._service.step())
            self._dispatch(self._service.drain_events())

    def _run_commands(self, block: bool) -> None:
        try:
            item = (
                self._commands.get(timeout=0.05)
                if block
                else self._commands.get_nowait()
            )
        except queue.Empty:
            return
        while True:
            fn, future = item
            try:
                future.set_result(fn())
            except Exception as exc:  # noqa: BLE001 - delivered to the awaiting handler
                future.set_exception(exc)
            try:
                item = self._commands.get_nowait()
            except queue.Empty:
                return

    def _dispatch(self, events) -> None:
        for event in events:
            stream = self._streams.get(event.request_id)
            if stream is None:
                continue
            if isinstance(event, TokenEvent):
                delta = (
                    ""
                    if event.token_id in self._stop_ids
                    else stream.decoder.push(event.token_id)
                )
                stream.post(("token", event.token_id, delta))
            elif isinstance(event, FinishEvent):
                self._streams.pop(event.request_id)
                tail = stream.decoder.finish()
                result = self._service._scheduler.results.get(event.request_id)
                error = result.state.error if result is not None else None
                stream.post(("finish", event.reason, tail, error))
