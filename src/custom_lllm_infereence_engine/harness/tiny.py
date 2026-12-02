"""A tiny, offline stand-in for a real checkpoint.

The byte tokenizer has no merges, so every UTF-8 byte is one token, which makes
partial-character splits real. Nothing here touches the network or the Hugging
Face cache. ``build_tiny_bundle`` is a drop-in ``ENGINE_BUILDER`` for the
serving app, so the full HTTP stack can run offline in CI.
"""

import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

EOS_TOKEN = "<|endoftext|>"
VOCAB_SIZE = 257  # 256 byte tokens + EOS
MAX_POSITIONS = 256


def write_byte_tokenizer(directory: Path) -> Path:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {character: index for index, character in enumerate(alphabet)}
    vocab[EOS_TOKEN] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens([EOS_TOKEN])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=EOS_TOKEN, pad_token=EOS_TOKEN
    )
    fast.save_pretrained(directory)
    return directory


def build_tiny_model(seed: int = 0) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=MAX_POSITIONS,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).to(torch.float32)
    model.eval()
    return model


def build_tiny_bundle(settings):
    """``ENGINE_BUILDER`` entry point: the whole serving stack on the tiny model."""
    from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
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
    from custom_lllm_infereence_engine.serving.runtime import ServiceBundle

    directory = write_byte_tokenizer(Path(tempfile.mkdtemp(prefix="tiny-tok-")))
    tokenizer = TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))
    model = build_tiny_model(seed=0)
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=torch.float32, block_size=settings.block_size
    )
    kv = KVCacheManager(
        spec, settings.num_blocks, device="cpu", model_key="tiny-harness@v1"
    )
    scheduler = ContinuousBatchingScheduler(
        model,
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
        model_id="tiny-harness",
        device="cpu",
        dtype="float32",
    )


def build_failing_bundle(settings):
    """``ENGINE_BUILDER`` entry point that fails at startup, to exercise readiness reporting."""
    raise RuntimeError("model artifacts are missing (simulated for the failure drill)")
