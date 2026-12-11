"""Per-layer runtime metrics recorded from the scheduler's measurement points."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.scheduler import ContinuousBatchingScheduler
from custom_lllm_infereence_engine.engine.scheduler.continuous_batching import STATS_WINDOW
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerConfig, TokenizerManager
from custom_lllm_infereence_engine.observability import Registry
from custom_lllm_infereence_engine.observability.runtime_metrics import RuntimeMetrics
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer
from tests.integration.test_scheduler import BLOCK, FakeClock, request


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("runtime_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


def _value(text: str, series: str) -> float:
    for line in text.splitlines():
        if line.startswith(series + " "):
            return float(line.split()[-1])
    raise AssertionError(f"series not rendered: {series}")


def _run(tokenizer, prompt="hello", max_new=4):
    model = build_tiny_model(seed=0)
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=next(model.parameters()).dtype, block_size=BLOCK
    )
    kv = KVCacheManager(spec, 128, device=torch.device("cpu"), model_key="tiny@rev0")
    registry = Registry()
    scheduler = ContinuousBatchingScheduler(
        model, tokenizer, kv, clock=FakeClock(), observer=RuntimeMetrics(registry)
    )
    scheduler.submit(request("r1", prompt, max_new=max_new))
    while scheduler.has_work():
        scheduler.step()
    return scheduler, registry.render()


def test_a_single_request_is_counted_at_each_layer(tokenizer):
    scheduler, text = _run(tokenizer)
    result = scheduler.results["r1"]
    prompt_tokens = len(result.prompt_token_ids)
    generated = len(result.generated_token_ids)

    assert _value(text, "engine_tokenize_seconds_count") == 1
    assert _value(text, "engine_tokenized_tokens_total") == prompt_tokens
    assert _value(text, "engine_prefill_tokens_total") == prompt_tokens
    # Each token after the first is fed back through one decode step; the last token is never fed.
    assert _value(text, "engine_decode_tokens_total") == generated - 1
    assert 'engine_forward_seconds_count{phase="prefill"}' in text
    assert 'engine_forward_seconds_count{phase="decode"}' in text
    assert _value(text, "engine_batch_rows_count") >= 2


def test_no_preemption_is_recorded_when_none_happen(tokenizer):
    # A counter that never moved is not rendered; a rendered value must be zero.
    _, text = _run(tokenizer)
    assert not any(
        line.startswith("engine_preemptions_total ") and float(line.split()[-1]) != 0
        for line in text.splitlines()
    )


def test_the_scheduler_keeps_only_a_recent_window_of_batch_history(tokenizer):
    scheduler, _ = _run(tokenizer)
    assert scheduler.stats.batch_sizes.maxlen == STATS_WINDOW
    assert scheduler.stats.step_tokens.maxlen == STATS_WINDOW


def test_the_default_observer_records_nothing_and_changes_no_output(tokenizer):
    model = build_tiny_model(seed=0)
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=next(model.parameters()).dtype, block_size=BLOCK
    )
    kv = KVCacheManager(spec, 128, device=torch.device("cpu"), model_key="tiny@rev0")
    scheduler = ContinuousBatchingScheduler(model, tokenizer, kv, clock=FakeClock())
    scheduler.submit(request("r1", "hello", max_new=4))
    while scheduler.has_work():
        scheduler.step()
    observed, _ = _run(tokenizer)
    assert (
        scheduler.results["r1"].generated_token_ids
        == observed.results["r1"].generated_token_ids
    )
