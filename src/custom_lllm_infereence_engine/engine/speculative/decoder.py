"""Single-request speculative decoding with dense caches and exact rollback.

Each round the draft proposes ``k`` tokens. The target scores them in one forward
pass, the acceptance rule keeps a prefix, and one more token is emitted (a
correction or a bonus). Both caches are then cropped back to the accepted
length, so a rejected draft leaves no trace. The request keeps one generator,
so seeded runs are reproducible.

The feature is behind ``SpeculativeConfig.enabled``, which reads
``ENGINE_SPECULATIVE``. It is off unless set. It is a single-request path, not
yet part of continuous batching.
"""

import os
from dataclasses import dataclass, field
from time import perf_counter

import torch
from transformers import DynamicCache

from custom_lllm_infereence_engine.engine.executor.forward import positions_from_mask
from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.sampling import (
    make_generator,
    validate_sampling,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerManager,
    encode_prompt,
)

from .verify import filtered_probs, verify_greedy, verify_stochastic


@dataclass(frozen=True)
class SpeculativeConfig:
    enabled: bool = False
    num_draft_tokens: int = 4

    def __post_init__(self) -> None:
        if type(self.num_draft_tokens) is not int or self.num_draft_tokens < 1:
            raise ValueError("num_draft_tokens must be a positive integer")

    @classmethod
    def from_env(cls, environ=os.environ) -> "SpeculativeConfig":
        raw = environ.get("ENGINE_SPECULATIVE", "0").strip().lower()
        if raw not in ("0", "1", "false", "true", "off", "on", ""):
            raise ValueError("ENGINE_SPECULATIVE must be 0/1, on/off or true/false")
        tokens = int(environ.get("ENGINE_SPECULATIVE_TOKENS", "4"))
        return cls(enabled=raw in ("1", "true", "on"), num_draft_tokens=tokens)


@dataclass
class SpeculativeStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    emitted: int = 0
    history: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float | None:
        return self.accepted / self.proposed if self.proposed else None

    @property
    def wasted_draft_tokens(self) -> int:
        return self.proposed - self.accepted


@dataclass(frozen=True)
class SpeculativeResult:
    request_id: str
    finish_reason: FinishReason
    generated_token_ids: tuple[int, ...]
    text: str
    stats: SpeculativeStats
    elapsed_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float | None:
        return (
            len(self.generated_token_ids) / self.elapsed_seconds
            if self.elapsed_seconds > 0
            else None
        )


class SpeculativeDecoder:

    def __init__(
        self,
        target,
        draft,
        tokenizer: TokenizerManager,
        config: SpeculativeConfig,
        *,
        context_limit: int,
    ) -> None:
        if not config.enabled:
            raise RuntimeError(
                "speculative decoding is disabled; set ENGINE_SPECULATIVE=1 to enable it"
            )
        if target.config.vocab_size != draft.config.vocab_size:
            raise ValueError("target and draft models must share a vocabulary size")
        if next(target.parameters()).device != next(draft.parameters()).device:
            raise ValueError("target and draft models must share a device")
        self._target = target.eval()
        self._draft = draft.eval()
        self._tokenizer = tokenizer
        self._k = config.num_draft_tokens
        self._limit = context_limit
        self._device = next(target.parameters()).device
        self._stop_ids = tokenizer.special_token_info.eos_token_ids

    def generate(
        self, request: InferenceRequest, *, seed: int | None = None, cancel_check=None
    ) -> SpeculativeResult:
        params: SamplingParams = request.sampling_params
        validate_sampling(params)
        prompt = encode_prompt(self._tokenizer, request.prompt)
        if len(prompt.input_ids) + params.max_new_tokens > self._limit:
            raise ValueError("prompt and output exceed the context limit")
        generator = make_generator(seed)
        started = perf_counter()
        stats = SpeculativeStats()
        committed = list(prompt.input_ids)
        prompt_length = len(committed)
        target_cache, draft_cache = DynamicCache(), DynamicCache()
        target_len = draft_len = 0
        generated: list[int] = []
        reason: FinishReason | None = None
        while reason is None:
            if cancel_check is not None and cancel_check():
                reason = FinishReason.CANCELLED
                break
            base = len(committed)
            # Draft proposes k tokens, feeding the not-yet-cached committed suffix first.
            draft_tokens, draft_rows, draft_cache, draft_len = self._propose(
                committed, draft_len, draft_cache, params, generator
            )
            # Target scores the pending committed suffix plus the proposals in one pass.
            target_rows, target_cache = self._score(
                committed, target_len, target_cache, draft_tokens
            )
            target_len = base + len(draft_tokens)
            accepted, emitted = self._verify(
                draft_tokens, draft_rows, target_rows, params, generator
            )
            stats.rounds += 1
            stats.proposed += len(draft_tokens)
            stats.accepted += accepted
            stats.history.append(accepted)
            # Roll both caches back to what was actually kept.
            _crop_to(target_cache, base + accepted)
            target_len = base + accepted
            _crop_to(draft_cache, min(draft_len, base + accepted))
            draft_len = min(draft_len, base + accepted)
            for token in emitted:
                committed.append(token)
                generated.append(token)
                stats.emitted += 1
                if token in self._stop_ids:
                    reason = FinishReason.EOS
                    break
                if len(generated) >= params.max_new_tokens:
                    reason = FinishReason.LENGTH
                    break
        visible = list(generated)
        if reason is FinishReason.EOS and visible and visible[-1] in self._stop_ids:
            visible = visible[:-1]
        return SpeculativeResult(
            request_id=request.request_id,
            finish_reason=reason,
            generated_token_ids=tuple(generated),
            text=self._tokenizer.decode(visible, skip_special_tokens=True),
            stats=stats,
            elapsed_seconds=perf_counter() - started,
        )

    def _propose(self, committed, draft_len, cache, params, generator):
        """Draft proposals and their draft distributions (rows), with the draft cache advanced."""
        pending = committed[draft_len:]
        tokens, rows = [], []
        feed = pending
        for _ in range(self._k):
            logits, cache = self._forward(
                self._draft, feed, committed_length=draft_len, cache=cache
            )
            draft_len += len(feed)
            probs = self._distribution(logits, params)
            token = self._draw(probs, params, generator)
            tokens.append(token)
            rows.append(probs)
            feed = [token]
        # The last proposal is not fed back, so the draft cache covers committed plus k-1 proposals.
        return tokens, torch.stack(rows), cache, draft_len

    def _score(self, committed, target_len, cache, draft_tokens):
        """Target rows: one per draft token, plus the bonus row after the last one."""
        pending = committed[target_len:]
        feed = pending + list(draft_tokens)
        logits, cache = self._forward_all(
            self._target, feed, committed_length=target_len, cache=cache
        )
        rows = logits[len(pending) - 1 : len(pending) - 1 + len(draft_tokens) + 1]
        return rows, cache

    def _verify(self, draft_tokens, draft_rows, target_rows, params, generator):
        if params.temperature == 0:
            return verify_greedy(draft_tokens, target_rows)
        target_probs = torch.stack(
            [self._distribution(row, params) for row in target_rows]
        )

        def uniform() -> float:
            return float(torch.rand(1, generator=generator))

        def categorical(distribution: torch.Tensor) -> int:
            return int(torch.multinomial(distribution, 1, generator=generator).item())

        return verify_stochastic(
            draft_tokens,
            draft_rows,
            target_probs,
            draw_uniform=uniform,
            draw_categorical=categorical,
        )

    def _forward(self, model, tokens, *, committed_length, cache):
        ids = torch.tensor([tokens], device=self._device)
        total = committed_length + len(tokens)
        mask = torch.ones(1, total, dtype=torch.long, device=self._device)
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions_from_mask(mask)[:, -len(tokens) :],
                cache=cache,
                use_cache=True,
            )
        return out.logits[0, -1, :], out.past_key_values

    def _forward_all(self, model, tokens, *, committed_length, cache):
        ids = torch.tensor([tokens], device=self._device)
        total = committed_length + len(tokens)
        mask = torch.ones(1, total, dtype=torch.long, device=self._device)
        with torch.inference_mode():
            out = model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions_from_mask(mask)[:, -len(tokens) :],
                cache=cache,
                use_cache=True,
            )
        return out.logits[0], out.past_key_values

    def _distribution(
        self, logits: torch.Tensor, params: SamplingParams
    ) -> torch.Tensor:
        if params.temperature == 0:
            probs = torch.zeros(logits.reshape(-1).shape[0], dtype=torch.float32)
            probs[int(torch.argmax(logits.reshape(-1).float()))] = 1.0
            return probs
        return filtered_probs(logits, params.temperature, params.top_k, params.top_p)

    def _draw(self, probs: torch.Tensor, params: SamplingParams, generator) -> int:
        if params.temperature == 0:
            return int(torch.argmax(probs).item())
        return int(torch.multinomial(probs, 1, generator=generator).item())


def _crop_to(cache: DynamicCache, length: int) -> None:
    """Roll a dense cache back to ``length`` tokens. DynamicCache.crop takes a negative count."""
    current = cache.get_seq_length()
    if current > length:
        cache.crop(length - current)


def speculative_for(
    target, draft, tokenizer, environ=os.environ, *, context_limit: int
):
    """Return a decoder when the flag is on, or None when it is off."""
    config = SpeculativeConfig.from_env(environ)
    if not config.enabled:
        return None
    return SpeculativeDecoder(
        target, draft, tokenizer, config, context_limit=context_limit
    )


__all__ = [
    "SpeculativeConfig",
    "SpeculativeDecoder",
    "SpeculativeResult",
    "SpeculativeStats",
    "speculative_for",
]
