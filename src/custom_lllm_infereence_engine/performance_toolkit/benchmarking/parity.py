"""Numerical and behavioural parity between execution paths on one model.

Each check compares one path with a reference and reports pass, fail, or
inconclusive. Greedy token IDs must match exactly. Logits must match within the
dtype tolerance. A path that cannot run here is reported as inconclusive, never
as a pass.
"""

import torch
from transformers import DynamicCache

from custom_lllm_infereence_engine.disaggregated.coordination import (
    DisaggregatedPipeline,
    HandoffCoordinator,
)
from custom_lllm_infereence_engine.disaggregated.decode import DecodeWorker
from custom_lllm_infereence_engine.disaggregated.kv_transport import InProcessTransport
from custom_lllm_infereence_engine.disaggregated.prefill import PrefillWorker
from custom_lllm_infereence_engine.engine.executor import (
    decode_step,
    forward_reference,
    prefill,
)
from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.runtime.engine import GenerationEngine
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
)
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerManager

LOGIT_TOLERANCE = {torch.float32: 1e-4, torch.float16: 5e-2, torch.bfloat16: 1e-1}


def _kv(model, block_size: int = 4, num_blocks: int = 256) -> KVCacheManager:
    spec = KVCacheSpec.from_model_config(
        model.config,
        compute_dtype=next(model.parameters()).dtype,
        block_size=block_size,
    )
    return KVCacheManager(
        spec, num_blocks, device=next(model.parameters()).device, model_key="parity@v1"
    )


def _request(prompt: str, max_new: int, rid: str) -> InferenceRequest:
    return InferenceRequest(
        prompt=prompt,
        request_id=rid,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )


def run_checks(
    model: torch.nn.Module,
    tokenizer: TokenizerManager,
    prompts: list[str],
    max_new_tokens: int,
) -> list[dict]:
    model.eval()
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    checks: list[dict] = []

    dense = GenerationEngine(model, tokenizer)
    dense_ids = [
        list(dense.generate(_request(p, max_new_tokens, f"d{i}")).generated_token_ids)
        for i, p in enumerate(prompts)
    ]

    paged = GenerationEngine(model, tokenizer, kv_cache=_kv(model))
    paged_ids = [
        list(paged.generate(_request(p, max_new_tokens, f"p{i}")).generated_token_ids)
        for i, p in enumerate(prompts)
    ]
    checks.append(_ids_check("paged_vs_dense_greedy_ids", dense_ids, paged_ids))

    kv = _kv(model, num_blocks=512)
    scheduler = ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(
            max_active_sequences=4, max_tokens_per_step=16, prefill_chunk_size=4
        ),
    )
    for i, prompt in enumerate(prompts):
        scheduler.submit(_request(prompt, max_new_tokens, f"b{i}"))
    scheduler.run_until_idle()
    batched_ids = [
        list(scheduler.results[f"b{i}"].generated_token_ids)
        for i in range(len(prompts))
    ]
    checks.append(_ids_check("batched_vs_dense_greedy_ids", dense_ids, batched_ids))

    prefill_kv, decode_kv = _kv(model), _kv(model)
    decode_worker = DecodeWorker(model, tokenizer, decode_kv, model_key="parity@v1")
    pipeline = DisaggregatedPipeline(
        PrefillWorker(model, tokenizer, prefill_kv, model_key="parity@v1"),
        decode_worker,
        InProcessTransport(decode_worker.accept),
        HandoffCoordinator(),
    )
    handoff_ids = []
    for i, prompt in enumerate(prompts):
        outcome = pipeline.run(_request(prompt, max_new_tokens, f"h{i}"))
        handoff_ids.append(
            list(outcome.outcome.generated_token_ids) if outcome.outcome else None
        )
    checks.append(
        _ids_check("disaggregated_vs_dense_greedy_ids", dense_ids, handoff_ids)
    )

    checks.append(
        _logits_check(model, tokenizer, prompts[0], dtype, device, max_new_tokens)
    )
    checks.append(
        _speculative_check(model, tokenizer, prompts, dense_ids, max_new_tokens)
    )
    return checks


def weak_draft_of(
    model: torch.nn.Module, seed: int = 1, scale: float = 0.2
) -> torch.nn.Module:
    """A deliberately different copy of the target, so speculation has real rejections to handle."""
    import copy

    draft = copy.deepcopy(model).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in draft.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(noise.to(device=parameter.device, dtype=parameter.dtype) * scale)
    return draft


def _speculative_check(model, tokenizer, prompts, dense_ids, max_new_tokens) -> dict:
    from custom_lllm_infereence_engine.engine.speculative import (
        SpeculativeConfig,
        SpeculativeDecoder,
    )

    draft = weak_draft_of(model)
    decoder = SpeculativeDecoder(
        model,
        draft,
        tokenizer,
        SpeculativeConfig(enabled=True, num_draft_tokens=3),
        context_limit=model.config.max_position_embeddings,
    )
    ids = []
    for index, prompt in enumerate(prompts):
        result = decoder.generate(_request(prompt, max_new_tokens, f"sp{index}"))
        ids.append(list(result.generated_token_ids))
    return _ids_check("speculative_vs_dense_greedy_ids", dense_ids, ids)


def _ids_check(name: str, reference: list, candidate: list) -> dict:
    if any(item is None for item in candidate):
        return {"name": name, "status": "fail", "detail": "a path produced no outcome"}
    matches = sum(1 for a, b in zip(reference, candidate) if a == b)
    status = "pass" if matches == len(reference) else "fail"
    return {
        "name": name,
        "status": status,
        "detail": f"{matches}/{len(reference)} prompts identical",
    }


def _logits_check(model, tokenizer, prompt: str, dtype, device, steps: int) -> dict:
    name = "cached_vs_reference_logits"
    tolerance = LOGIT_TOLERANCE.get(dtype)
    if tolerance is None:
        return {
            "name": name,
            "status": "inconclusive",
            "detail": f"no tolerance for dtype {dtype}",
        }
    ids = list(tokenizer.encode(prompt).input_ids)
    tensor = torch.tensor([ids], device=device)
    mask = torch.ones_like(tensor)
    step = prefill(model, tensor, mask)
    cache = step.cache
    sequence = list(ids)
    worst = float(
        (step.logits.float() - forward_reference(model, tensor, mask).float())
        .abs()
        .max()
    )
    logits = step.logits
    for _ in range(steps):
        token = int(logits.argmax(-1))
        sequence.append(token)
        full = torch.tensor([sequence], device=device)
        ones = torch.ones_like(full)
        logits, cache = decode_step(
            model, torch.tensor([[token]], device=device), ones, cache
        )
        worst = max(
            worst,
            float(
                (logits.float() - forward_reference(model, full, ones).float())
                .abs()
                .max()
            ),
        )
    status = "pass" if worst <= tolerance else "fail"
    return {
        "name": name,
        "status": status,
        "max_abs_diff": worst,
        "tolerance": tolerance,
        "detail": f"max |Δlogit| {worst:.2e} vs {tolerance:.0e}",
    }
