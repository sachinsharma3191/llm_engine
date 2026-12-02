"""Break one model build into phases: weight load versus tokenizer, KV pool and scheduler.

Run on the host (or in a container) against a model already in the Hugging Face cache:

    python benchmarks/build_phases.py --model Qwen/Qwen2.5-1.5B-Instruct --device mps --repeats 3
"""

import argparse
import json
import time

import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.scheduler import ContinuousBatchingScheduler
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager


def one_build(model_id: str, device: torch.device, precision: PrecisionType) -> dict:
    started = time.perf_counter()
    loaded = ModelLoader.load(model_id, device, precision)
    weights = time.perf_counter() - started

    started = time.perf_counter()
    tokenizer = TokenizerManager(TokenizerConfig(model_id, local_files_only=True))
    tokenizer_seconds = time.perf_counter() - started

    started = time.perf_counter()
    spec = KVCacheSpec.from_model_config(loaded.model.config, compute_dtype=next(loaded.model.parameters()).dtype, block_size=16)
    kv = KVCacheManager(spec, 512, device=device, model_key=model_id)
    kv_seconds = time.perf_counter() - started

    started = time.perf_counter()
    ContinuousBatchingScheduler(loaded.model, tokenizer, kv)
    scheduler_seconds = time.perf_counter() - started
    return {
        "weights_s": round(weights, 3),
        "tokenizer_s": round(tokenizer_seconds, 3),
        "kv_pool_s": round(kv_seconds, 3),
        "scheduler_s": round(scheduler_seconds, 3),
        "total_s": round(weights + tokenizer_seconds + kv_seconds + scheduler_seconds, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    precision = {"float32": PrecisionType.FP32, "float16": PrecisionType.FP16, "bfloat16": PrecisionType.BF16}[args.dtype]
    device = torch.device(args.device)
    runs = [one_build(args.model, device, precision) for _ in range(args.repeats)]
    print(json.dumps({"model": args.model, "device": args.device, "dtype": args.dtype, "runs": runs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
