"""Single-request generation: prefill, decode loop, stop policy and terminal outcomes.

``GenerationEngine`` owns no scheduling. One call to ``generate`` runs one
request from prompt to a terminal state, reusing ``RequestState`` for lifecycle
and timing. The batched, multi-request scheduler arrives in a later phase.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.executor import (
    decode_step,
    forward_reference,
    prefill,
)
from custom_lllm_infereence_engine.engine.sampling import (
    make_generator,
    select_next_token,
    validate_sampling,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    ContextBudget,
    TokenizerManager,
    encode_prompt,
)

from .request import InferenceRequest, RequestState, RequestStatus, SamplingParams


class ExecutionMode(StrEnum):
    """CACHED reuses the KV cache. RECOMPUTE re-runs the full sequence each step.

    RECOMPUTE is the reference: slower, and only used to check CACHED.
    """

    CACHED = "cached"
    RECOMPUTE = "recompute"


class FinishReason(StrEnum):
    EOS = "eos"
    LENGTH = "length"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class GenerationResult:
    """Terminal outcome of one request.

    ``generated_token_ids`` includes the EOS token when generation stopped on
    EOS, matching ``model.generate``. ``text`` leaves out that stop token and
    any other special tokens.
    """

    request_id: str
    finish_reason: FinishReason
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    text: str
    state: RequestState

    @property
    def status(self) -> RequestStatus:
        return self.state.status


class GenerationEngine:
    """Generate from one request at a time on the model's own device."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: TokenizerManager,
        *,
        context_limit: int | None = None,
    ) -> None:
        if not isinstance(tokenizer, TokenizerManager):
            raise TypeError("tokenizer must be a TokenizerManager")
        model_limit = context_limit
        if model_limit is None:
            model_limit = getattr(
                getattr(model, "config", None), "max_position_embeddings", None
            )
        if model_limit is None:
            raise ValueError("context_limit is required when the model reports none")

        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._device = next(model.parameters()).device
        self._budget = ContextBudget(
            model_context_limit=model_limit,
            tokenizer_context_limit=None,
        )
        self._stop_ids = tokenizer.special_token_info.eos_token_ids

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def context_limit(self) -> int:
        return self._budget.effective_context_limit

    def generate(
        self,
        request: InferenceRequest,
        *,
        seed: int | None = None,
        mode: ExecutionMode = ExecutionMode.CACHED,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        """Run one request to a terminal state.

        Invalid input (sampling settings, empty prompt, context overflow) raises
        ``ValueError`` before any state is created. Failures during model
        execution do not raise: they return a ``FAILED`` result whose state
        carries the error. ``cancel_check`` is polled before prefill and before
        every decode step.
        """
        params: SamplingParams = request.sampling_params
        validate_sampling(params)
        mode = ExecutionMode(mode)
        generator = make_generator(seed)

        prompt = encode_prompt(self._tokenizer, request.prompt, budget=self._budget)
        self._budget.validate(len(prompt.input_ids), params.max_new_tokens)

        state = RequestState(request=request)
        state.prompt_token_ids = list(prompt.input_ids)
        state.scheduled_timestamp = perf_counter()
        state.transition_to(RequestStatus.PREFILLING)

        try:
            return self._run(state, params, generator, mode, cancel_check)
        except Exception as exc:  # noqa: BLE001 - reported on the state, not raised
            if not state.is_terminal():
                state.mark_failed(f"{type(exc).__name__}: {exc}")
            return self._result(state, FinishReason.FAILED)

    def _run(
        self,
        state: RequestState,
        params: SamplingParams,
        generator: torch.Generator | None,
        mode: ExecutionMode,
        cancel_check: Callable[[], bool] | None,
    ) -> GenerationResult:
        if cancel_check is not None and cancel_check():
            state.cancel()
            return self._result(state, FinishReason.CANCELLED)

        prompt_ids = torch.tensor([state.prompt_token_ids], device=self._device)
        mask = torch.ones_like(prompt_ids)

        state.prefill_start_time = perf_counter()
        cache = None
        if mode is ExecutionMode.CACHED:
            step = prefill(self._model, prompt_ids, mask)
            logits, cache = step.logits, step.cache
        else:
            logits = forward_reference(self._model, prompt_ids, mask)
        state.prefill_end_time = perf_counter()

        while True:
            token_id = select_next_token(logits[0], params, generator)
            state.append_token(token_id)

            if token_id in self._stop_ids:
                state.mark_completed()
                return self._result(state, FinishReason.EOS)
            if len(state.generated_token_ids) >= params.max_new_tokens:
                state.mark_completed()
                return self._result(state, FinishReason.LENGTH)

            if state.status is RequestStatus.PREFILLING:
                state.transition_to(RequestStatus.DECODING)

            if cancel_check is not None and cancel_check():
                state.cancel()
                return self._result(state, FinishReason.CANCELLED)

            # The new token is in the sequence from here on, so the mask grows first.
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            logits, cache = self._next_logits(state, token_id, mask, cache, mode)

    def _next_logits(
        self,
        state: RequestState,
        token_id: int,
        mask: torch.Tensor,
        cache,
        mode: ExecutionMode,
    ):
        """Next-token logits after ``token_id``; ``mask`` already includes it."""
        if mode is ExecutionMode.CACHED:
            token = torch.tensor([[token_id]], device=self._device)
            return decode_step(self._model, token, mask, cache)

        sequence = state.prompt_token_ids + state.generated_token_ids
        full = torch.tensor([sequence], device=self._device)
        return forward_reference(self._model, full, torch.ones_like(full)), None

    def _result(self, state: RequestState, reason: FinishReason) -> GenerationResult:
        generated = tuple(state.generated_token_ids)
        visible = generated
        if reason is FinishReason.EOS and visible and visible[-1] in self._stop_ids:
            visible = visible[:-1]
        text = self._tokenizer.decode(visible, skip_special_tokens=True)
        return GenerationResult(
            request_id=state.request.request_id,
            finish_reason=reason,
            prompt_token_ids=tuple(state.prompt_token_ids),
            generated_token_ids=generated,
            text=text,
            state=state,
        )
