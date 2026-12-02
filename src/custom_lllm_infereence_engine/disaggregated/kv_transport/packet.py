"""Versioned prefill-to-decode handoff packet.

Layout: a safetensors file (no pickle) holding ``keys`` and ``values`` with
shape ``[layers, kv_heads, length, head_dim]``, plus a JSON metadata block
under ``__metadata__.handoff``. The metadata carries everything the decode side
must check before it trusts the tensors: version, model and tokenizer identity,
dtype, shape, prompt tokens, the first sampled token, and the sampler's RNG
state, so sampling continues with no reset.
"""

import hashlib
import json
import struct
from dataclasses import asdict, dataclass

import torch
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save

from custom_lllm_infereence_engine.engine.tokenizer import TokenizerManager

HANDOFF_VERSION = 1


class HandoffError(ValueError):
    """The packet is malformed, from another version, or does not match this worker."""


@dataclass(frozen=True)
class HandoffMetadata:
    version: int
    request_id: str
    model_key: str
    tokenizer_id: str
    dtype: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    prompt_tokens: tuple[int, ...]
    first_token: int
    start_position: int
    length: int
    temperature: float
    top_k: int
    top_p: float
    max_new_tokens: int
    generator_state_hex: str | None

    def to_json(self) -> str:
        data = asdict(self)
        data["prompt_tokens"] = list(self.prompt_tokens)
        return json.dumps(data, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "HandoffMetadata":
        data = json.loads(text)
        data["prompt_tokens"] = tuple(data["prompt_tokens"])
        return cls(**data)


_TOKENIZER_IDS: dict[int, str] = {}


def tokenizer_identity(tokenizer: TokenizerManager) -> str:
    """Stable fingerprint of the vocabulary and special tokens, cached per object."""
    cached = _TOKENIZER_IDS.get(id(tokenizer))
    if cached is not None:
        return cached
    vocab = sorted(tokenizer.tokenizer.get_vocab().items())
    specials = tokenizer.special_token_info
    payload = json.dumps(
        {
            "vocab": vocab,
            "eos": sorted(specials.eos_token_ids),
            "pad": specials.effective_pad.token_id if specials.effective_pad else None,
        },
        sort_keys=True,
    ).encode()
    identity = (
        f"{type(tokenizer.tokenizer).__name__}:{hashlib.sha256(payload).hexdigest()}"
    )
    _TOKENIZER_IDS[id(tokenizer)] = identity
    return identity


def encode_packet(
    metadata: HandoffMetadata, keys: torch.Tensor, values: torch.Tensor
) -> bytes:
    if keys.shape != values.shape or keys.dim() != 4:
        raise HandoffError(
            "keys and values must share a [layers, heads, length, dim] shape"
        )
    tensors = {
        "keys": keys.detach().contiguous().cpu(),
        "values": values.detach().contiguous().cpu(),
    }
    return safetensors_save(tensors, metadata={"handoff": metadata.to_json()})


def decode_packet(data: bytes) -> tuple[HandoffMetadata, torch.Tensor, torch.Tensor]:
    """Parse and structurally validate a packet. Raises HandoffError on any defect."""
    if len(data) < 8:
        raise HandoffError("packet is truncated before its header")
    header_length = struct.unpack("<Q", data[:8])[0]
    if header_length > len(data) - 8:
        raise HandoffError("packet is truncated inside its header")
    try:
        header = json.loads(data[8 : 8 + header_length])
        metadata = HandoffMetadata.from_json(header["__metadata__"]["handoff"])
        tensors = safetensors_load(data)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a malformed packet
        raise HandoffError(f"packet cannot be parsed: {exc}") from exc
    if metadata.version != HANDOFF_VERSION:
        raise HandoffError(f"unsupported handoff version {metadata.version}")
    keys = tensors.get("keys")
    values = tensors.get("values")
    if keys is None or values is None or keys.shape != values.shape:
        raise HandoffError("packet is missing matching keys and values")
    expected = (
        metadata.num_layers,
        metadata.num_kv_heads,
        metadata.length,
        metadata.head_dim,
    )
    if tuple(keys.shape) != expected:
        raise HandoffError(
            f"tensor shape {tuple(keys.shape)} does not match metadata {expected}"
        )
    if metadata.length != len(metadata.prompt_tokens) or metadata.start_position != 0:
        raise HandoffError("positions do not cover the prompt contiguously from zero")
    return metadata, keys, values
