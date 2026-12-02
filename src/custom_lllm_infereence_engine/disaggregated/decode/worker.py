"""Decode side: validate a handoff, load its KV, and generate to exactly one terminal event."""

from dataclasses import dataclass

import numpy as np
import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, PagedModelRunner
from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import SamplingParams
from custom_lllm_infereence_engine.engine.sampling import select_next_token
from custom_lllm_infereence_engine.engine.tokenizer import TokenizerManager

from ..kv_transport.packet import (
    HandoffError,
    HandoffMetadata,
    decode_packet,
    tokenizer_identity,
)


@dataclass(frozen=True)
class DecodeOutcome:
    request_id: str
    finish_reason: FinishReason
    generated_token_ids: tuple[int, ...]
    text: str
    error: str | None = None


@dataclass
class _Job:
    metadata: HandoffMetadata
    generator_state: torch.Tensor | None


class DecodeWorker:

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: TokenizerManager,
        kv: KVCacheManager,
        *,
        model_key: str,
    ) -> None:
        self._model = model.eval()
        self._tokenizer = tokenizer
        self._kv = kv
        self._runner = PagedModelRunner(model, kv)
        self._model_key = model_key
        self._tokenizer_id = tokenizer_identity(tokenizer)
        self._stop_ids = tokenizer.special_token_info.eos_token_ids
        self._jobs: dict[str, _Job] = {}
        self.accepted = 0
        self.rejected = 0
        self.outcomes: dict[str, DecodeOutcome] = {}

    @property
    def kv(self) -> KVCacheManager:
        return self._kv

    def accept(self, payload: bytes) -> tuple[str, str]:
        """Transport handler: validate, load the KV, and record the job. Returns (status, detail)."""
        try:
            metadata, keys, values = decode_packet(payload)
            self._check(metadata, keys)
        except HandoffError as exc:
            self.rejected += 1
            return "rejected", str(exc)
        rid = metadata.request_id
        if rid in self._jobs or rid in self.outcomes:
            return "rejected", f"request {rid} is already owned here"
        try:
            cached = self._kv.open(rid, list(metadata.prompt_tokens))
            new = list(metadata.prompt_tokens[cached:])
            self._kv.prepare(rid, len(new))
            self._kv.commit(rid, new, keys[:, :, cached:], values[:, :, cached:])
        except (
            Exception
        ) as exc:  # noqa: BLE001 - roll the sequence back, report the failure
            if self._kv.has_sequence(rid):
                self._kv.release(rid)
            self.rejected += 1
            return "rejected", f"KV load failed: {exc}"
        generator_state = (
            torch.from_numpy(
                np.frombuffer(
                    bytes.fromhex(metadata.generator_state_hex), dtype=np.uint8
                ).copy()
            )
            if metadata.generator_state_hex
            else None
        )
        self._jobs[rid] = _Job(metadata, generator_state)
        self.accepted += 1
        return "ok", "accepted"

    def run(self, request_id: str, *, cancelled=lambda: False) -> DecodeOutcome:
        """Generate from the handed-over state. Emits exactly one outcome per request."""
        if request_id in self.outcomes:
            raise RuntimeError(f"terminal outcome already emitted for {request_id}")
        job = self._jobs.pop(request_id, None)
        if job is None:
            raise KeyError(f"no accepted handoff for {request_id}")
        meta = job.metadata
        params = SamplingParams(
            temperature=meta.temperature,
            top_k=meta.top_k,
            top_p=meta.top_p,
            max_new_tokens=meta.max_new_tokens,
        )
        generator = None
        if job.generator_state is not None:
            generator = torch.Generator(device="cpu")
            generator.set_state(job.generator_state)
        generated = [meta.first_token]
        try:
            if meta.first_token in self._stop_ids:
                outcome = self._finish(request_id, FinishReason.EOS, generated)
            elif len(generated) >= params.max_new_tokens:
                outcome = self._finish(request_id, FinishReason.LENGTH, generated)
            else:
                outcome = self._loop(
                    request_id, params, generator, generated, cancelled
                )
        except (
            Exception
        ) as exc:  # noqa: BLE001 - failure is a terminal outcome, not a raise
            outcome = self._finish(
                request_id,
                FinishReason.FAILED,
                generated,
                error=f"{type(exc).__name__}: {exc}",
            )
        return outcome

    def _loop(self, rid, params, generator, generated, cancelled) -> DecodeOutcome:
        while True:
            if cancelled():
                return self._finish(rid, FinishReason.CANCELLED, generated)
            logits = self._runner.decode(rid, generated[-1])
            token = select_next_token(logits[0], params, generator)
            generated.append(token)
            if token in self._stop_ids:
                return self._finish(rid, FinishReason.EOS, generated)
            if len(generated) >= params.max_new_tokens:
                return self._finish(rid, FinishReason.LENGTH, generated)

    def cancel(self, request_id: str) -> None:
        self._jobs.pop(request_id, None)
        if self._kv.has_sequence(request_id):
            self._kv.release(request_id)

    def _finish(self, rid, reason, generated, error=None) -> DecodeOutcome:
        if self._kv.has_sequence(rid):
            self._kv.release(rid)
        visible = list(generated)
        if reason is FinishReason.EOS and visible and visible[-1] in self._stop_ids:
            visible = visible[:-1]
        outcome = DecodeOutcome(
            request_id=rid,
            finish_reason=reason,
            generated_token_ids=tuple(generated),
            text=self._tokenizer.decode(visible, skip_special_tokens=True),
            error=error,
        )
        self.outcomes[rid] = outcome
        return outcome

    def _check(self, meta: HandoffMetadata, keys: torch.Tensor) -> None:
        spec = self._kv.spec
        if meta.model_key != self._model_key:
            raise HandoffError(
                f"model mismatch: {meta.model_key!r} != {self._model_key!r}"
            )
        if meta.tokenizer_id != self._tokenizer_id:
            raise HandoffError("tokenizer mismatch")
        if meta.dtype != str(spec.compute_dtype):
            raise HandoffError(f"dtype mismatch: {meta.dtype} != {spec.compute_dtype}")
        if (meta.num_layers, meta.num_kv_heads, meta.head_dim) != (
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_dim,
        ):
            raise HandoffError("KV shape does not match this worker's model")
        if keys.dtype != spec.storage_dtype and keys.dtype != spec.compute_dtype:
            raise HandoffError("tensor dtype does not match the KV contract")
        if not meta.prompt_tokens or meta.first_token < 0:
            raise HandoffError("handoff carries no prompt or first token")
        for token in meta.prompt_tokens:
            if not 0 <= token < self._tokenizer.vocabulary_size:
                raise HandoffError(f"prompt token {token} is outside the vocabulary")
