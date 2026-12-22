"""Per-user key-value context cache (not the transformer KV cache).

Keys:
    user:{id}:profile        computed profile + the data version it was built from
    user:{id}:query_history  last N (prompt, operation, result_summary) tuples
    user:{id}:viz_state      last chart type, params and period

In-memory, TTL + LRU bounded. The interface is small on purpose so a Redis
backend could replace `TTLCache` without touching the pipeline.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Optional


class TTLCache:
    def __init__(self, max_entries: int = 10_000, clock: Callable[[], float] = time.monotonic):
        self._data: "OrderedDict[str, tuple[Any, float]]" = OrderedDict()
        self._max = max_entries
        self._clock = clock
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            value, expires = item
            if expires <= self._clock():
                del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl_s: float) -> None:
        with self._lock:
            self._data[key] = (value, self._clock() + ttl_s)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def delete_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._data if k.startswith(prefix)]
            for k in keys:
                del self._data[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class UserContextCache:
    def __init__(self, settings, clock: Callable[[], float] = time.monotonic):
        self.s = settings
        self.store = TTLCache(settings.cache_max_entries, clock)

    @staticmethod
    def key(user_id: str, kind: str) -> str:
        return f"user:{user_id}:{kind}"

    # profile -----------------------------------------------------------
    def get_profile(self, user_id: str, data_version: str) -> Optional[dict]:
        entry = self.store.get(self.key(user_id, "profile"))
        if entry is None or entry.get("data_version") != data_version:
            return None  # stale profile (data changed) counts as a miss
        return entry["profile"]

    def set_profile(self, user_id: str, profile: dict, data_version: str) -> None:
        self.store.set(self.key(user_id, "profile"),
                       {"profile": profile, "data_version": data_version}, self.s.profile_ttl_s)

    # query history ------------------------------------------------------
    def get_history(self, user_id: str) -> list[dict]:
        return list(self.store.get(self.key(user_id, "query_history")) or [])

    def append_history(self, user_id: str, prompt: str, operation: list[dict], result_summary: str) -> None:
        hist = self.get_history(user_id)
        hist.append({"prompt": prompt, "operation": operation, "result_summary": result_summary})
        hist = hist[-self.s.history_size:]
        self.store.set(self.key(user_id, "query_history"), hist, self.s.history_ttl_s)

    # viz state ------------------------------------------------------------
    def get_viz_state(self, user_id: str) -> dict:
        return dict(self.store.get(self.key(user_id, "viz_state")) or {})

    def set_viz_state(self, user_id: str, state: dict) -> None:
        self.store.set(self.key(user_id, "viz_state"), state, self.s.viz_ttl_s)

    # invalidation ---------------------------------------------------------
    def invalidate_user(self, user_id: str) -> int:
        return self.store.delete_prefix(f"user:{user_id}:")

    def invalidate_all(self) -> None:
        self.store.clear()
