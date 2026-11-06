"""Redis-backed JSON cache for expensive analysis results (insights, pair tests, fitted models)."""

import hashlib
import json
from typing import Any

import redis

from app.core.config import settings

_client: redis.Redis | None = None


def client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _client


def make_key(namespace: str, *parts: Any) -> str:
    digest = hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()
    return f"amarnama:{namespace}:{digest}"


def get_json(key: str) -> Any | None:
    try:
        raw = client().get(key)
    except redis.RedisError:
        return None                     # a cache outage only costs recomputation
    return json.loads(raw) if raw else None


def set_json(key: str, value: Any, ttl: int | None = None) -> None:
    try:
        client().set(key, json.dumps(value, default=str), ex=ttl or settings.CACHE_TTL_SECONDS)
    except redis.RedisError:
        pass


def cached(key: str, compute, ttl: int | None = None) -> Any:
    """Return the cached value for `key`, computing and storing it on a miss."""
    value = get_json(key)
    if value is None:
        value = compute()
        set_json(key, value, ttl)
    return value
