"""Data parallel routing: each request is owned by exactly one worker."""

from .routing import shard_for

__all__ = ["shard_for"]
