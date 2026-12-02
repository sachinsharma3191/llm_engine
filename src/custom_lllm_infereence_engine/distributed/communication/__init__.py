"""Gloo process-group lifecycle with explicit timeouts and clean teardown."""

from datetime import timedelta

import torch.distributed as dist


def init_gloo(
    rank: int, world_size: int, init_method: str, timeout_seconds: float = 60.0
) -> None:
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} outside world size {world_size}")
    if dist.is_initialized():
        raise RuntimeError("A process group is already initialized in this process")
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_seconds),
    )


def destroy() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
