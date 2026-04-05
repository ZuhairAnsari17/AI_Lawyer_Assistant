"""
AI Lawyer - Query Cache Layer
Supports Redis (primary) with automatic in-memory LRU fallback.

Features:
- Transparent Redis / in-memory switching
- JSON serialization for query answers
- TTL-based expiry
- Safe: all cache errors are caught and logged; the app always continues
"""

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Optional

from AI_Lawyer.utils.logging_setup import logger


# ============================================================
# IN-MEMORY LRU CACHE  (fallback when Redis is unavailable)
# ============================================================

class _LRUCache:
    """Thread-unsafe but fast in-process LRU cache with TTL."""

    def __init__(self, max_size: int = 500):
        self._store: OrderedDict[str, tuple] = OrderedDict()  # key → (value, expires_at)
        self.max_size = max_size

    def get(self, key: str) -> Optional[Any]:
        if key not in self._store:
            return None
        value, expires_at = self._store[key]
        if expires_at and time.time() > expires_at:
            del self._store[key]
            return None
        # Move to end (most recently used)
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: int = 3600) -> None:
        expires_at = time.time() + ttl if ttl else None
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, expires_at)
        # Evict oldest if over capacity
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def flush(self) -> None:
        self._store.clear()

    def size(self) -> int:
        return len(self._store)


# ============================================================
# REDIS CACHE
# ============================================================

class _RedisCache:
    """Thin wrapper around redis-py with JSON serialization."""

    def __init__(self, host: str, port: int, db: int, key_prefix: str):
        import redis
        self._prefix = key_prefix
        self._client = redis.Redis(
            host=host,
            port=port,
            db=db,
            socket_connect_timeout=2,
            socket_timeout=2,
            decode_responses=True,
        )
        # Validate connection immediately
        self._client.ping()
        logger.info(f"✅ Redis connected at {host}:{port} db={db}")

    def _key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str) -> Optional[Any]:
        raw = self._client.get(self._key(key))
        if raw is None:
            return None
        return json.loads(raw)

    def set(self, key: str, value: Any, ttl: int = 3600) -> None:
        self._client.setex(self._key(key), ttl, json.dumps(value))

    def delete(self, key: str) -> None:
        self._client.delete(self._key(key))

    def flush(self) -> None:
        # Only flushes keys with our prefix, not the whole Redis db
        keys = self._client.keys(f"{self._prefix}*")
        if keys:
            self._client.delete(*keys)

    def size(self) -> int:
        return len(self._client.keys(f"{self._prefix}*"))

    def ping(self) -> bool:
        try:
            return self._client.ping()
        except Exception:
            return False


# ============================================================
# UNIFIED CACHE MANAGER
# ============================================================

class CacheManager:
    """
    Unified cache that tries Redis first, falls back to in-memory LRU.

    Usage:
        cache = CacheManager.from_config(config_manager)
        cache.set_answer("What is bail?", "Bail is...")
        answer = cache.get_answer("What is bail?")
    """

    def __init__(
        self,
        backend: str = "memory",
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        key_prefix: str = "ai_lawyer:",
        query_cache_ttl: int = 3600,
        retrieval_cache_ttl: int = 1800,
        max_memory_items: int = 500,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.query_ttl = query_cache_ttl
        self.retrieval_ttl = retrieval_cache_ttl
        self._backend_name = "none"

        if not enabled:
            logger.info("🔕 Cache is DISABLED in config")
            self._backend = None
            return

        # Try Redis if configured
        if backend == "redis":
            try:
                self._backend = _RedisCache(
                    host=redis_host,
                    port=redis_port,
                    db=redis_db,
                    key_prefix=key_prefix,
                )
                self._backend_name = "redis"
                logger.info("🗄️  Cache backend: Redis")
                return
            except Exception as e:
                logger.warning(
                    f"⚠️  Redis unavailable ({e}). Falling back to in-memory LRU cache."
                )

        # In-memory fallback (or explicit memory backend)
        self._backend = _LRUCache(max_size=max_memory_items)
        self._backend_name = "memory"
        logger.info(f"🧠 Cache backend: in-memory LRU (max={max_memory_items} items)")

    # ── key helpers ─────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        """Stable SHA-256 key from query text."""
        return hashlib.sha256(text.strip().lower().encode()).hexdigest()[:32]

    def _answer_key(self, query: str, domain: str = "") -> str:
        return f"ans:{domain}:{self._hash(query)}"

    def _retrieval_key(self, query: str, domain: str = "", top_k: int = 8) -> str:
        return f"ret:{domain}:{top_k}:{self._hash(query)}"

    # ── public API ──────────────────────────────────────────

    def get_answer(self, query: str, domain: str = "") -> Optional[str]:
        """Return cached LLM answer or None."""
        if not self.enabled or self._backend is None:
            return None
        try:
            return self._backend.get(self._answer_key(query, domain))
        except Exception as e:
            logger.warning(f"Cache get_answer error: {e}")
            return None

    def set_answer(self, query: str, answer: str, domain: str = "") -> None:
        """Cache an LLM answer."""
        if not self.enabled or self._backend is None:
            return
        try:
            self._backend.set(self._answer_key(query, domain), answer, ttl=self.query_ttl)
        except Exception as e:
            logger.warning(f"Cache set_answer error: {e}")

    def get_retrieval(self, query: str, domain: str = "", top_k: int = 8) -> Optional[list]:
        """Return cached list of serialized document dicts or None."""
        if not self.enabled or self._backend is None:
            return None
        try:
            return self._backend.get(self._retrieval_key(query, domain, top_k))
        except Exception as e:
            logger.warning(f"Cache get_retrieval error: {e}")
            return None

    def set_retrieval(self, query: str, docs_data: list, domain: str = "", top_k: int = 8) -> None:
        """Cache serialized retrieval results."""
        if not self.enabled or self._backend is None:
            return
        try:
            self._backend.set(
                self._retrieval_key(query, domain, top_k),
                docs_data,
                ttl=self.retrieval_ttl,
            )
        except Exception as e:
            logger.warning(f"Cache set_retrieval error: {e}")

    def invalidate_query(self, query: str, domain: str = "") -> None:
        """Delete a specific query from cache."""
        if not self.enabled or self._backend is None:
            return
        try:
            self._backend.delete(self._answer_key(query, domain))
            self._backend.delete(self._retrieval_key(query, domain))
        except Exception as e:
            logger.warning(f"Cache invalidate error: {e}")

    def flush(self) -> None:
        """Clear the entire cache."""
        if self._backend:
            try:
                self._backend.flush()
                logger.info("🧹 Cache flushed")
            except Exception as e:
                logger.warning(f"Cache flush error: {e}")

    def stats(self) -> dict:
        """Return basic cache statistics."""
        return {
            "enabled": self.enabled,
            "backend": self._backend_name,
            "size": self._backend.size() if self._backend else 0,
            "query_ttl_seconds": self.query_ttl,
            "retrieval_ttl_seconds": self.retrieval_ttl,
        }

    def is_redis_alive(self) -> bool:
        """Check if the Redis backend is reachable."""
        if self._backend_name != "redis":
            return False
        try:
            return self._backend.ping()
        except Exception:
            return False

    # ── factory ─────────────────────────────────────────────

    @classmethod
    def from_config(cls, config_manager) -> "CacheManager":
        """Build a CacheManager from the app's ConfigurationManager."""
        try:
            cfg = config_manager.get_caching_config()
            return cls(
                backend=cfg.backend,
                redis_host=cfg.redis_host,
                redis_port=cfg.redis_port,
                redis_db=cfg.redis_db,
                key_prefix=cfg.key_prefix,
                query_cache_ttl=cfg.query_cache_ttl,
                retrieval_cache_ttl=cfg.retrieval_cache_ttl,
                max_memory_items=cfg.max_memory_items,
                enabled=cfg.enabled,
            )
        except Exception as e:
            logger.warning(f"CacheManager.from_config failed ({e}); using disabled cache")
            return cls(enabled=False)
