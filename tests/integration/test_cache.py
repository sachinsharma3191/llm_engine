"""The control-plane cache: round trips, expiry, fail-open behaviour, and cached scans.

Redis cases run when ENGINE_TEST_REDIS_URL is set, for example:
    docker run -d --name engine-redis -p 56379:6379 redis:7-alpine
    ENGINE_TEST_REDIS_URL=redis://localhost:56379/0 pytest tests/integration/test_cache.py
"""

import os
import time
import uuid

import pytest

from custom_lllm_infereence_engine.serving import models as models_module
from custom_lllm_infereence_engine.serving.cache import NullCache, RedisCache, open_cache

REDIS_URL = os.environ.get("ENGINE_TEST_REDIS_URL")


class DictCache:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, ttl_seconds):
        self.values[key] = value


def test_null_cache_always_misses():
    cache = NullCache()
    cache.set("k", 1, 10)
    assert cache.get("k") is None
    assert isinstance(open_cache(None), NullCache)


def test_a_dead_redis_fails_open_instead_of_raising():
    cache = RedisCache("redis://127.0.0.1:1/0")
    assert cache.get("anything") is None
    cache.set("anything", 1, 10)  # must not raise
    cache.close()


@pytest.mark.skipif(not REDIS_URL, reason="set ENGINE_TEST_REDIS_URL to run the Redis cases")
class TestRedis:

    def test_values_round_trip_with_json(self):
        cache = RedisCache(REDIS_URL)
        key = f"t-{uuid.uuid4().hex[:8]}"
        cache.set(key, {"models": ["a", "b"], "bytes": 42}, 60)
        assert cache.get(key) == {"models": ["a", "b"], "bytes": 42}
        cache.close()

    def test_values_expire_after_the_ttl(self):
        cache = RedisCache(REDIS_URL)
        key = f"t-{uuid.uuid4().hex[:8]}"
        cache.set(key, "short", 0.2)
        assert cache.get(key) == "short"
        time.sleep(0.4)
        assert cache.get(key) is None
        cache.close()


def test_installed_scan_is_cached_between_catalog_reads(monkeypatch):
    calls = {"n": 0}

    def scan(self):
        calls["n"] += 1
        return {"owner/model"}

    monkeypatch.setattr(models_module.ModelManager, "_scan_installed", scan)
    manager = models_module.ModelManager(
        settings=None, builder=None, store=None, install=None, release=None, active=None, finish=None, cache=DictCache()
    )
    first = manager.installed_ids()
    second = manager.installed_ids()
    assert first == second == {"owner/model"}
    assert calls["n"] == 1


def test_expected_sizes_are_cached_for_the_hub_lookup(monkeypatch):
    calls = {"n": 0}

    def hub(model_id):
        calls["n"] += 1
        return 1234

    monkeypatch.setattr(models_module, "_expected_bytes_from_hub", hub)
    cache = DictCache()
    assert models_module.expected_bytes("owner/x", cache) == 1234
    assert models_module.expected_bytes("owner/x", cache) == 1234
    assert calls["n"] == 1
