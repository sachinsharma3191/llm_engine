"""Spawn one process per rank, run a sharded forward, and check it against one rank."""

import importlib
import os
import socket
import tempfile

import torch
import torch.multiprocessing as mp

from custom_lllm_infereence_engine.distributed.communication import destroy, init_gloo

from .llama import TensorParallelLlama


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def load_model(spec: tuple[str, str, dict]) -> torch.nn.Module:
    module_name, attribute, kwargs = spec
    return getattr(importlib.import_module(module_name), attribute)(**kwargs)


def _rank_main(
    rank, world_size, init_method, spec, token_ids, out_path, fail_rank, timeout
):
    init_gloo(rank, world_size, init_method, timeout_seconds=timeout)
    try:
        model = load_model(spec).eval()
        sharded = TensorParallelLlama(model, rank, world_size)
        ids = torch.tensor([token_ids])
        logits = sharded.forward(ids, fail_before_collective=(rank == fail_rank))
        if rank == 0:
            torch.save(logits, out_path)
    finally:
        destroy()


def run_tensor_parallel(
    spec: tuple[str, str, dict],
    token_ids: list[int],
    world_size: int = 2,
    *,
    fail_rank: int | None = None,
    timeout_seconds: float = 60.0,
) -> torch.Tensor:
    """Run the sharded forward across ``world_size`` processes and return rank 0's logits."""
    init_method = f"tcp://127.0.0.1:{free_port()}"
    with tempfile.TemporaryDirectory() as directory:
        out_path = os.path.join(directory, "logits.pt")
        mp.spawn(
            _rank_main,
            args=(
                world_size,
                init_method,
                spec,
                token_ids,
                out_path,
                fail_rank,
                timeout_seconds,
            ),
            nprocs=world_size,
            join=True,
        )
        return torch.load(out_path)
