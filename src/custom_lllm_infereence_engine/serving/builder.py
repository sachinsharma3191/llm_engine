"""Default runtime builder: loads a real checkpoint and wires the engine stack."""

import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.observability import EventLog, Registry
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig

from .runtime import ServiceBundle
from .settings import ServingSettings

_DTYPES = {
    "float32": PrecisionType.FP32,
    "float16": PrecisionType.FP16,
    "bfloat16": PrecisionType.BF16,
}


def build_default_bundle(settings: ServingSettings) -> ServiceBundle:
    device = (
        torch.device(settings.device)
        if settings.device
        else DeviceManager.detect_device()
    )
    loaded = ModelLoader.load(
        settings.model_id,
        device,
        _DTYPES[settings.dtype],
        revision=settings.revision,
        local_files_only=settings.local_files_only,
    )
    tokenizer = TokenizerManager(
        TokenizerConfig(
            settings.model_id,
            revision=settings.revision,
            local_files_only=settings.local_files_only,
        )
    )
    spec = KVCacheSpec.from_model_config(
        loaded.model.config,
        compute_dtype=next(loaded.model.parameters()).dtype,
        block_size=settings.block_size,
    )
    kv = KVCacheManager(
        spec,
        settings.num_blocks,
        device=device,
        model_key=f"{settings.model_id}@{settings.revision}",
    )
    scheduler = ContinuousBatchingScheduler(
        loaded.model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(
            max_active_sequences=settings.max_active_sequences,
            max_waiting=settings.max_waiting,
            max_tokens_per_step=settings.max_tokens_per_step,
            prefill_chunk_size=settings.prefill_chunk_size,
        ),
    )
    service = ReliableService(
        scheduler,
        clock=__import__("time").monotonic,
        config=ServiceConfig(
            default_deadline_seconds=settings.default_deadline_seconds
        ),
        registry=Registry(),
        log=EventLog(),
    )
    service.start()
    return ServiceBundle(
        service=service,
        tokenizer=tokenizer,
        model_id=settings.model_id,
        device=str(device),
        dtype=settings.dtype,
    )
