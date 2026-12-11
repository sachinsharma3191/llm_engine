"""Per-layer runtime metrics: the scheduler's measurement points written to the registry.

Producers are the scheduler hooks (engine.scheduler.observer). Labels are bounded by
metrics.ALLOWED_VALUES, so the series count does not grow with traffic.
"""

from custom_lllm_infereence_engine.engine.scheduler.observer import SchedulerObserver
from custom_lllm_infereence_engine.observability.metrics import Registry

TOKENIZE_BUCKETS = (0.00005, 0.0002, 0.001, 0.005, 0.02, 0.1, 0.5)
FORWARD_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)


class RuntimeMetrics(SchedulerObserver):
    """Registers the per-layer series once and records the scheduler's hooks into them."""

    def __init__(self, registry: Registry) -> None:
        self.registry = registry
        self._tokenize = registry.histogram(
            "engine_tokenize_seconds", "Prompt encoding time at submission", TOKENIZE_BUCKETS
        )
        self._prompt_tokens_encoded = registry.counter(
            "engine_tokenized_tokens_total", "Prompt tokens produced by the tokenizer"
        )
        self._forward = registry.histogram(
            "engine_forward_seconds",
            "Batched model forward time, by the phases in the batch",
            FORWARD_BUCKETS,
            ("phase",),
        )
        self._batch_rows = registry.histogram(
            "engine_batch_rows", "Sequences per batched forward", BATCH_BUCKETS
        )
        self._prefill_tokens = registry.counter(
            "engine_prefill_tokens_total", "Prompt tokens processed by prefill"
        )
        self._decode_tokens = registry.counter(
            "engine_decode_tokens_total", "Tokens processed by decode steps"
        )
        self._preemptions = registry.counter(
            "engine_preemptions_total", "Running sequences evicted to free KV blocks"
        )

    def tokenized(self, seconds: float, tokens: int) -> None:
        self._tokenize.observe(seconds)
        self._prompt_tokens_encoded.inc(tokens)

    def forward(
        self,
        *,
        seconds: float,
        rows: int,
        prefill_tokens: int,
        decode_tokens: int,
    ) -> None:
        if prefill_tokens and decode_tokens:
            phase = "mixed"
        elif prefill_tokens:
            phase = "prefill"
        else:
            phase = "decode"
        self._forward.observe(seconds, phase=phase)
        self._batch_rows.observe(rows)
        if prefill_tokens:
            self._prefill_tokens.inc(prefill_tokens)
        if decode_tokens:
            self._decode_tokens.inc(decode_tokens)

    def preempted(self) -> None:
        self._preemptions.inc()
