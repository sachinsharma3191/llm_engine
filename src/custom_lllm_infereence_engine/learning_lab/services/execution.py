"""Running engine work without blocking the event loop.

Torch operations are synchronous and can take hundreds of milliseconds. Doing
them inside an async handler would stall every other request, including the
frontend's progress polls, so they run on a worker thread.

A semaphore bounds how many heavy operations run at once, and the bound is
one by default. That is not timidity: MPS has a single command queue and the
CPU kernels contend for cache, so two large benchmarks running together
measure contention rather than the kernel. A latency number produced under
contention is worse than no number, so the profiler endpoints queue.

Light work — reading a format specification, deriving a bias — is arithmetic
on a handful of integers and runs inline.
"""

import asyncio
from contextlib import asynccontextmanager

from custom_lllm_infereence_engine.learning_lab import limits

_semaphore: asyncio.Semaphore | None = None


def _get_semaphore() -> asyncio.Semaphore:
    """Created lazily, so it binds to the running loop."""

    global _semaphore

    if _semaphore is None:
        _semaphore = asyncio.Semaphore(
            limits.MAX_CONCURRENT_HEAVY_OPERATIONS
        )

    return _semaphore


def reset() -> None:
    """Drop the semaphore, so a new event loop gets a fresh one."""

    global _semaphore

    _semaphore = None


@asynccontextmanager
async def heavy_slot():
    """Wait for permission to run a resource-intensive operation."""

    semaphore = _get_semaphore()

    async with semaphore:
        yield


async def run_heavy(function, *args, **kwargs):
    """Run a blocking engine call on a worker thread, one at a time.

    The timeout is a wall-clock budget: an operation that overruns it is
    abandoned rather than left to hold the only slot indefinitely. The
    thread itself cannot be killed, so this bounds the *waiting* rather than
    the work, which is the honest guarantee to make.
    """

    async with heavy_slot():

        return await asyncio.wait_for(
            asyncio.to_thread(function, *args, **kwargs),
            timeout=limits.HEAVY_OPERATION_TIMEOUT_SECONDS,
        )


async def run_light(function, *args, **kwargs):
    """Run a small synchronous call off the loop, without queueing.

    Used for work that touches tensors but only tiny ones — a per-element
    table of at most a few thousand values. Off the loop because torch still
    holds the GIL for parts of it; unqueued because waiting behind a
    benchmark would make the interface feel broken.
    """

    return await asyncio.to_thread(function, *args, **kwargs)
