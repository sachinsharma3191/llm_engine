"""Serving configuration. Read from the environment with explicit defaults."""

import os
from dataclasses import dataclass, field


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant. Answer the user's request directly and "
    "completely, with clear examples when they help. If a question rests on a false "
    "premise or describes an event you do not recognise, say so briefly instead of "
    "inventing details."
)


@dataclass(frozen=True)
class ServingSettings:
    model_id: str = "Qwen/Qwen2.5-0.5B"
    revision: str | None = None
    device: str | None = None  # None: auto-detect
    dtype: str = "float32"
    block_size: int = 16
    # 2048 blocks of 16 tokens hold 32k tokens of KV state: a long history plus a long reply.
    num_blocks: int = 2048
    max_active_sequences: int = 8
    max_waiting: int = 64
    max_tokens_per_step: int = 256
    prefill_chunk_size: int = 128
    max_concurrent_requests: int = 32
    max_prompt_chars: int = 32_768
    # The ceiling for one request. Replies stop at end-of-sequence well before it.
    max_new_tokens_limit: int = 4096
    default_deadline_seconds: float | None = 120.0
    stream_idle_timeout_seconds: float = 60.0
    # Admin endpoints (drain, resume) are disabled unless a token is configured.
    admin_token: str | None = None
    # Prepended to chat requests that do not bring their own system message.
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # SQLite file for model jobs and the active model. ":memory:" is for tests only.
    state_db: str = "engine-state.sqlite3"
    # Build from the local Hugging Face cache only. Set by the model manager after a download.
    local_files_only: bool = False
    # Optional Redis URL for control-plane caching. Empty means no cache.
    cache_url: str | None = None
    # Operator history: one JSON line per sample in this directory. None disables it.
    reports_dir: str | None = "var/reports"
    # Seconds between history samples. 0 disables the sampler (history still reads).
    report_sample_seconds: float = 10.0
    # Where operators open the observability tools. None means not deployed here.
    prometheus_url: str | None = None
    grafana_url: str | None = None
    langfuse_url: str | None = None
    jaeger_url: str | None = None
    # Request traces go to Langfuse only when all three are set. The secret is never printed.
    langfuse_host: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = field(default=None, repr=False)
    # OTLP/HTTP collector base URL for request spans. None disables span export.
    otel_endpoint: str | None = None
    # Where load tests send traffic: the engine's own address. Admin routes run in this process.
    loadtest_target: str = "http://127.0.0.1:8000"

    def __post_init__(self) -> None:
        if self.report_sample_seconds < 0:
            raise ValueError("report_sample_seconds must not be negative")
        for name in (
            "block_size",
            "num_blocks",
            "max_active_sequences",
            "max_waiting",
            "max_tokens_per_step",
            "prefill_chunk_size",
            "max_concurrent_requests",
            "max_prompt_chars",
            "max_new_tokens_limit",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("dtype must be float32, float16 or bfloat16")

    @classmethod
    def from_env(cls, prefix: str = "ENGINE_") -> "ServingSettings":
        def read(name, cast, default):
            raw = os.environ.get(prefix + name)
            return default if raw is None or raw == "" else cast(raw)

        base = cls()
        return cls(
            model_id=read("MODEL_ID", str, base.model_id),
            revision=read("REVISION", str, base.revision),
            device=read("DEVICE", str, base.device),
            dtype=read("DTYPE", str, base.dtype),
            block_size=read("BLOCK_SIZE", int, base.block_size),
            num_blocks=read("NUM_BLOCKS", int, base.num_blocks),
            max_active_sequences=read("MAX_ACTIVE", int, base.max_active_sequences),
            max_waiting=read("MAX_WAITING", int, base.max_waiting),
            max_concurrent_requests=read(
                "MAX_CONCURRENT", int, base.max_concurrent_requests
            ),
            max_tokens_per_step=read(
                "MAX_TOKENS_PER_STEP", int, base.max_tokens_per_step
            ),
            prefill_chunk_size=read("PREFILL_CHUNK_SIZE", int, base.prefill_chunk_size),
            max_prompt_chars=read("MAX_PROMPT_CHARS", int, base.max_prompt_chars),
            max_new_tokens_limit=read(
                "MAX_NEW_TOKENS_LIMIT", int, base.max_new_tokens_limit
            ),
            default_deadline_seconds=read(
                "DEADLINE_SECONDS", float, base.default_deadline_seconds
            ),
            stream_idle_timeout_seconds=read(
                "STREAM_IDLE_SECONDS", float, base.stream_idle_timeout_seconds
            ),
            admin_token=read("ADMIN_TOKEN", str, base.admin_token),
            system_prompt=read("SYSTEM_PROMPT", str, base.system_prompt),
            state_db=read("STATE_DB", str, base.state_db),
            cache_url=read("CACHE_URL", str, base.cache_url),
            reports_dir=read("REPORTS_DIR", str, base.reports_dir),
            report_sample_seconds=read(
                "REPORT_SAMPLE_SECONDS", float, base.report_sample_seconds
            ),
            prometheus_url=read("PROMETHEUS_URL", str, base.prometheus_url),
            grafana_url=read("GRAFANA_URL", str, base.grafana_url),
            langfuse_url=read("LANGFUSE_URL", str, base.langfuse_url),
            jaeger_url=read("JAEGER_URL", str, base.jaeger_url),
            langfuse_host=read("LANGFUSE_HOST", str, base.langfuse_host),
            langfuse_public_key=read("LANGFUSE_PUBLIC_KEY", str, base.langfuse_public_key),
            langfuse_secret_key=read("LANGFUSE_SECRET_KEY", str, base.langfuse_secret_key),
            otel_endpoint=read("OTEL_ENDPOINT", str, base.otel_endpoint),
            loadtest_target=read("LOADTEST_TARGET", str, base.loadtest_target),
        )
