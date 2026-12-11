"""Default runtime builder: loads a real checkpoint and wires the engine stack."""

import time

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
from custom_lllm_infereence_engine.observability.runtime_metrics import RuntimeMetrics
from custom_lllm_infereence_engine.observability.otel import RequestSpans
from custom_lllm_infereence_engine.observability.tracing import LangfuseExporter
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig

from .runtime import ServiceBundle
from .settings import ServingSettings

_DTYPES = {
    "float32": PrecisionType.FP32,
    "float16": PrecisionType.FP16,
    "bfloat16": PrecisionType.BF16,
}


def _fan_out(sinks):
    """Each sink gets every terminal record. One failing sink does not stop the others."""

    def emit(record: dict) -> None:
        for sink in sinks:
            try:
                sink(record)
            except Exception:  # noqa: BLE001 - tracing never reaches the request path
                pass

    return emit


def build_default_bundle(settings: ServingSettings) -> ServiceBundle:
    device = (
        torch.device(settings.device)
        if settings.device
        else DeviceManager.detect_device()
    )
    registry = Registry()
    runtime = RuntimeMetrics(registry)
    load_started = time.perf_counter()
    loaded = ModelLoader.load(
        settings.model_id,
        device,
        _DTYPES[settings.dtype],
        revision=settings.revision,
        local_files_only=settings.local_files_only,
    )
    load_seconds = time.perf_counter() - load_started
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
        observer=runtime,
    )
    sinks = []
    if settings.langfuse_host and settings.langfuse_public_key and settings.langfuse_secret_key:
        sinks.append(
            LangfuseExporter(
                settings.langfuse_host,
                settings.langfuse_public_key,
                settings.langfuse_secret_key,
                registry,
            ).submit
        )
    if settings.otel_endpoint:
        sinks.append(RequestSpans(settings.otel_endpoint).record)
    trace_sink = _fan_out(sinks) if sinks else None
    service = ReliableService(
        scheduler,
        clock=time.monotonic,
        config=ServiceConfig(
            default_deadline_seconds=settings.default_deadline_seconds
        ),
        registry=registry,
        trace_sink=trace_sink,
        log=EventLog(),
    )
    registry.gauge(
        "engine_model_load_seconds", "Time to load the checkpoint at startup"
    ).set(load_seconds)
    service.start()
    return ServiceBundle(
        service=service,
        tokenizer=tokenizer,
        model_id=settings.model_id,
        device=str(device),
        dtype=settings.dtype,
    )
