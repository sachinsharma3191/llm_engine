"""Worker process main loop. Runs in a spawned child, one model replica per worker."""

import os
import time

import torch

from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.distributed.tensor_parallel.runner import load_model


def worker_main(rank, model_spec, tokenizer_dir, inbox, outbox, context_limit):
    torch.set_num_threads(1)
    model = load_model(model_spec).eval()
    tokenizer = TokenizerManager(TokenizerConfig(tokenizer_dir, local_files_only=True))
    engine = GenerationEngine(model, tokenizer, context_limit=context_limit)
    outbox.put(("ready", rank, None, None))
    while True:
        message = inbox.get()
        kind = message[0]
        if kind == "shutdown":
            outbox.put(("bye", rank, None, None))
            return
        if kind == "fault":
            # Test hook: simulate a hung worker or a crashed process.
            if message[1] == "hang":
                time.sleep(10_000)
            os._exit(3)
        if kind == "generate":
            for payload in message[1]:
                request = InferenceRequest(
                    prompt=payload["prompt"],
                    request_id=payload["request_id"],
                    sampling_params=SamplingParams(
                        temperature=payload["temperature"],
                        max_new_tokens=payload["max_new_tokens"],
                    ),
                )
                try:
                    result = engine.generate(request)
                    outbox.put(
                        (
                            "result",
                            rank,
                            request.request_id,
                            {
                                "generated_token_ids": list(result.generated_token_ids),
                                "text": result.text,
                                "finish_reason": result.finish_reason.value,
                            },
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - reported to the router
                    outbox.put(
                        (
                            "error",
                            rank,
                            request.request_id,
                            f"{type(exc).__name__}: {exc}",
                        )
                    )
