"""Deterministic request-to-worker assignment."""

import hashlib


def shard_for(request_id: str, world_size: int) -> int:
    """Stable rank for a request ID. The same ID always maps to the same rank."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    digest = hashlib.sha256(request_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % world_size
