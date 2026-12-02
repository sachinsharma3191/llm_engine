"""Optional Redis cache for control-plane reads.

It caches what the model manager asks for repeatedly: the installed-model scan
and Hub size lookups. It never holds model weights, which are far too large for
Redis and are read from the disk cache. Every call fails open: if Redis is down,
the caller gets a miss and does the work itself. A cache can make the control
plane faster, but it can never make it fail.
"""

import json
import logging
from typing import Any

log = logging.getLogger(__name__)


class NullCache:
    """No cache configured. Every read is a miss."""

    def get(self, key: str) -> Any | None:
        return None

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        return None

    def delete(self, key: str) -> None:
        return None

    def ping(self) -> bool:
        return False

    def close(self) -> None:
        return None


class RedisCache:
    def __init__(self, url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)

    def get(self, key: str) -> Any | None:
        try:
            raw = self._client.get(f"engine:{key}")
        except Exception as exc:  # noqa: BLE001 - a cache failure is a miss, never an error
            log.warning("cache read failed for %s: %s", key, exc)
            return None
        return json.loads(raw) if raw is not None else None

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        try:
            self._client.set(f"engine:{key}", json.dumps(value), px=int(ttl_seconds * 1000))
        except Exception as exc:  # noqa: BLE001
            log.warning("cache write failed for %s: %s", key, exc)

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:  # noqa: BLE001
            return False

    def delete(self, key: str) -> None:
        try:
            self._client.delete(f"engine:{key}")
        except Exception as exc:  # noqa: BLE001
            log.warning("cache delete failed for %s: %s", key, exc)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass


def open_cache(url: str | None):
    return RedisCache(url) if url else NullCache()
