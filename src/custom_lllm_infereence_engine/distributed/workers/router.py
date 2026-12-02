"""Data-parallel router: owns worker processes, shards requests, and enforces timeouts.

Every blocking wait is bounded. A worker that hangs is terminated after its
timeout, and a worker that exits is detected by liveness. Either way the
failure is reported against its rank, and the other ranks still return their
results. Results are keyed by request ID, so a duplicate reply is counted and
dropped rather than returned twice.
"""

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field

from custom_lllm_infereence_engine.distributed.data_parallel.routing import shard_for
from custom_lllm_infereence_engine.engine.runtime.request import InferenceRequest

from .errors import WorkerCrashed, WorkerError, WorkerTimeout, WorkerUnavailable
from .process import worker_main


@dataclass
class GatherResult:
    results: dict[str, dict] = field(default_factory=dict)
    failures: dict[str, WorkerError] = field(default_factory=dict)
    duplicates: int = 0


class DataParallelRouter:

    def __init__(
        self,
        model_spec: tuple[str, str, dict],
        tokenizer_dir: str,
        world_size: int,
        *,
        context_limit: int | None = None,
        timeout_seconds: float = 60.0,
        start_timeout_seconds: float = 120.0,
    ) -> None:
        if type(world_size) is not int or world_size < 1:
            raise ValueError("world_size must be a positive integer")
        self.world_size = world_size
        self._timeout = timeout_seconds
        self._context = mp.get_context("spawn")
        self._inboxes = []
        self._outboxes = []
        self._procs = []
        self._dead: dict[int, str] = {}
        for rank in range(world_size):
            inbox = self._context.Queue()
            outbox = self._context.Queue()
            proc = self._context.Process(
                target=worker_main,
                args=(rank, model_spec, tokenizer_dir, inbox, outbox, context_limit),
                daemon=True,
            )
            proc.start()
            self._inboxes.append(inbox)
            self._outboxes.append(outbox)
            self._procs.append(proc)
        try:
            for rank in range(world_size):
                self._expect(rank, "ready", start_timeout_seconds)
        except WorkerError:
            self.close(timeout_seconds=5.0)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def _expect(self, rank: int, kind: str, timeout: float):
        try:
            message = self._outboxes[rank].get(timeout=timeout)
        except queue.Empty as exc:
            self._fail(rank, WorkerTimeout(rank, f"no {kind!r} within {timeout}s"))
            raise WorkerError(rank, self._dead[rank]) from exc
        if message[0] != kind:
            raise WorkerError(rank, f"expected {kind!r}, got {message[0]!r}")
        return message

    def _fail(self, rank: int, error: WorkerError) -> None:
        proc = self._procs[rank]
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=5.0)
        self._dead.setdefault(rank, error.args[0].split(": ", 1)[1])

    def generate(self, requests: list[InferenceRequest]) -> GatherResult:
        outcome = GatherResult()
        by_rank: dict[int, list[dict]] = {}
        for request in requests:
            rank = shard_for(request.request_id, self.world_size)
            if rank in self._dead:
                outcome.failures[request.request_id] = WorkerUnavailable(
                    rank, self._dead[rank]
                )
                continue
            by_rank.setdefault(rank, []).append(
                {
                    "request_id": request.request_id,
                    "prompt": request.prompt,
                    "temperature": request.sampling_params.temperature,
                    "max_new_tokens": request.sampling_params.max_new_tokens,
                }
            )
        remaining: dict[int, int] = {}
        for rank, payloads in by_rank.items():
            self._inboxes[rank].put(("generate", payloads))
            remaining[rank] = len(payloads)

        for rank, payloads in by_rank.items():
            seen: set[str] = set()
            while remaining[rank] > 0:
                reply = self._await_reply(rank)
                if isinstance(reply, WorkerError):
                    self._abandon(rank, reply, payloads, seen, outcome)
                    break
                kind, _, request_id, body = reply
                remaining[rank] -= 1
                if request_id in seen:
                    outcome.duplicates += 1
                    continue
                seen.add(request_id)
                if kind == "result":
                    outcome.results[request_id] = body
                else:
                    outcome.failures[request_id] = WorkerError(rank, body)
        return outcome

    def _await_reply(self, rank: int):
        """One reply from ``rank``, or a WorkerError once it is dead or silent past the timeout.

        Polls in short slices so a crashed process is seen right away rather
        than after the whole timeout.
        """
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                return self._outboxes[rank].get(timeout=0.25)
            except queue.Empty:
                if not self._procs[rank].is_alive():
                    try:
                        return self._outboxes[rank].get(timeout=0.25)
                    except queue.Empty:
                        return WorkerCrashed(
                            rank, f"exited with code {self._procs[rank].exitcode}"
                        )
                if time.monotonic() >= deadline:
                    return WorkerTimeout(rank, f"no reply within {self._timeout}s")

    def _abandon(self, rank, error, payloads, seen, outcome) -> None:
        self._fail(rank, error)
        for payload in payloads:
            if payload["request_id"] not in seen:
                outcome.failures[payload["request_id"]] = error

    def inject_fault(self, rank: int, kind: str) -> None:
        """Test hook: make one worker hang or crash on its next message."""
        self._inboxes[rank].put(("fault", kind))

    def close(self, timeout_seconds: float = 10.0) -> None:
        for rank, proc in enumerate(self._procs):
            if proc.is_alive() and rank not in self._dead:
                self._inboxes[rank].put(("shutdown",))
        for proc in self._procs:
            proc.join(timeout=timeout_seconds)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
        for inbox in self._inboxes:
            inbox.close()
        for outbox in self._outboxes:
            outbox.close()
