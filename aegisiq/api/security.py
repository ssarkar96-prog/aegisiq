"""API security: API-key authentication, role-based permissions, document access groups,
per-key rate limiting and a structured (JSON-lines) query log.

Roles (each includes the ones before it):
  viewer   ask questions, list/investigate anomalies, read documents they have access to
  analyst  + structured metrics and read-only SQL
  admin    + re-ingest, evaluation jobs, sees every document
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)
ROLES = ["viewer", "analyst", "admin"]


@dataclass(frozen=True)
class Identity:
    user: str
    role: str = "viewer"
    groups: frozenset[str] = field(default_factory=frozenset)

    def has_role(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)

    @property
    def access_groups(self) -> set[str] | None:
        """Groups for document filtering; None = unrestricted (admins)."""
        return None if self.role == "admin" else set(self.groups)


DEV_IDENTITY = Identity(user="dev", role="admin")


class KeyStore:
    def __init__(self, spec: str | None):
        self.keys: dict[str, Identity] = {}
        if not spec:
            return
        raw = Path(spec).read_text(encoding="utf-8") if os.path.exists(spec) else spec
        for key, info in json.loads(raw).items():
            role = info.get("role", "viewer")
            if role not in ROLES:
                raise ValueError(f"unknown role {role!r} for user {info.get('user')}")
            self.keys[key] = Identity(user=info.get("user", "unknown"), role=role,
                                      groups=frozenset(info.get("groups", [])))

    @property
    def enabled(self) -> bool:
        return bool(self.keys)

    def resolve(self, key: str | None) -> Identity | None:
        if not self.enabled:
            return DEV_IDENTITY
        return self.keys.get(key or "")


class RateLimiter:
    """Token bucket per identity: ``per_minute`` requests, refilled continuously."""

    def __init__(self, per_minute: int):
        self.rate = per_minute / 60.0
        self.capacity = float(per_minute)
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, who: str) -> bool:
        if self.capacity <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(who, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.buckets[who] = (tokens, now)
                return False
            self.buckets[who] = (tokens - 1, now)
            return True


class QueryLog:
    """Append-only JSON-lines audit log of questions and answers, plus in-memory counters."""

    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.counters = {"queries": 0, "abstained": 0, "low_confidence": 0, "latency_ms_total": 0.0}
        self.by_intent: dict[str, int] = {}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict) -> None:
        with self.lock:
            self.counters["queries"] += 1
            self.counters["abstained"] += int(entry.get("abstained", False))
            self.counters["low_confidence"] += int(entry.get("confidence") == "low")
            self.counters["latency_ms_total"] += entry.get("latency_ms", 0.0)
            intent = entry.get("intent", "unknown")
            self.by_intent[intent] = self.by_intent.get(intent, 0) + 1
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, default=str) + "\n")

    def stats(self) -> dict:
        n = self.counters["queries"] or 1
        return {"queries": self.counters["queries"], "by_intent": self.by_intent,
                "abstention_rate": round(self.counters["abstained"] / n, 3),
                "low_confidence_rate": round(self.counters["low_confidence"] / n, 3),
                "mean_latency_ms": round(self.counters["latency_ms_total"] / n, 1)}


class FeedbackLog:
    """"Was this answer right?" votes: appended to a JSON-lines file, kept in memory for the summary, and
    printed to stdout so they also show up in the hosting provider's logs (Render's disk is wiped on
    every deploy, its logs are not)."""

    def __init__(self, path: Path | None, keep: int = 500):
        from collections import deque

        self.path = path
        self.lock = threading.Lock()
        self.recent: "deque[dict]" = deque(maxlen=keep)
        self.counts = {"up": 0, "down": 0}
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict) -> None:
        with self.lock:
            self.counts[entry["rating"]] = self.counts.get(entry["rating"], 0) + 1
            self.recent.append(entry)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, default=str) + "\n")
        print("FEEDBACK " + json.dumps(entry, default=str), flush=True)

    def summary(self) -> dict:
        with self.lock:
            return {"counts": dict(self.counts), "recent": list(self.recent)[-200:][::-1]}
