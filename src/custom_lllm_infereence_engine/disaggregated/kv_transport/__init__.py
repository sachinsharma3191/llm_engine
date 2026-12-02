"""Prefill-to-decode transport: a versioned packet, checksummed frames, bounded loopback."""

from .loopback import (
    InProcessTransport,
    LoopbackReceiver,
    LoopbackSender,
    TransportError,
    TransportStats,
)
from .packet import (
    HANDOFF_VERSION,
    HandoffError,
    HandoffMetadata,
    decode_packet,
    encode_packet,
    tokenizer_identity,
)

__all__ = [
    "HANDOFF_VERSION",
    "HandoffError",
    "HandoffMetadata",
    "InProcessTransport",
    "LoopbackReceiver",
    "LoopbackSender",
    "TransportError",
    "TransportStats",
    "decode_packet",
    "encode_packet",
    "tokenizer_identity",
]
