"""Operational guardrails: token budget, PII redaction + audit log, circuit breaker."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Callable


# ------------------------------------------------------------------ tokens
def estimate_tokens(text: str) -> int:
    """~4 chars/token heuristic. Conservative and dependency-free; good enough
    for budgeting (we budget with headroom rather than exact counts)."""
    return max(1, len(text) // 4 + 1)


def messages_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += 4 + estimate_tokens(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(m["tool_calls"]))
    return total


class TokenBudget:
    """Caps input + output tokens per LLM call. If the context is too large it
    trims in order of least value: few-shot history, then profile detail, then
    the oldest tool results (truncated, never dropped, so the model keeps the
    tool_call/tool pairing)."""

    def __init__(self, budget: int, max_output: int):
        self.budget = budget
        self.max_output = max_output

    @property
    def input_limit(self) -> int:
        return self.budget - self.max_output

    def fits(self, messages: list[dict], tools_tokens: int = 0) -> bool:
        return messages_tokens(messages) + tools_tokens <= self.input_limit

    def trim(self, messages: list[dict], tools_tokens: int = 0) -> tuple[list[dict], bool]:
        msgs = [dict(m) for m in messages]
        if self.fits(msgs, tools_tokens):
            return msgs, False
        sys = msgs[0]
        for marker in ("### Recent questions from this user", "### Profile detail"):
            if self.fits(msgs, tools_tokens):
                break
            content = sys["content"]
            if marker in content:
                head, _, tail = content.partition(marker)
                nxt = tail.find("\n### ")
                sys["content"] = head + (tail[nxt + 1:] if nxt >= 0 else "")
        for m in msgs:
            if self.fits(msgs, tools_tokens):
                break
            if m.get("role") == "tool" and len(m.get("content", "")) > 600:
                m["content"] = m["content"][:600] + '..."truncated": true}'
        if not self.fits(msgs, tools_tokens):
            # Last resort: hard-cut the system prompt tail (rules are at the top).
            over = (messages_tokens(msgs) + tools_tokens - self.input_limit) * 4
            sys["content"] = sys["content"][: max(800, len(sys["content"]) - over)]
        return msgs, True


# --------------------------------------------------------------- redaction
class Redactor:
    """user_name and merchant_name are PII for this exercise: they must never
    reach the logs. Longest terms first so 'Jose BazBaz' wins over 'Jose'."""

    def __init__(self, user_names: list[str], merchant_names: list[str]):
        terms = []
        for n in user_names:
            terms.append((n, "[USER]"))
            terms.extend((part, "[USER]") for part in n.split() if len(part) > 2)
        terms.extend((m, "[MERCHANT]") for m in merchant_names)
        terms.sort(key=lambda t: len(t[0]), reverse=True)
        self._patterns = [(re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.I), r) for t, r in terms]

    SECRET_PATTERNS = [
        (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD_OR_ACCOUNT]"),
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
        (re.compile(r"\b(password|passcode|cvv|pin)\b(\s*[:=]?\s*)\S+", re.I), r"\1\2[SECRET]"),
    ]

    def __call__(self, text: str) -> str:
        if not text:
            return text
        for pat, repl in self.SECRET_PATTERNS:
            text = pat.sub(repl, text)
        for pat, repl in self._patterns:
            text = pat.sub(repl, text)
        return text


class AuditLogger:
    """Append-only JSONL. One line per request, PII redacted."""

    def __init__(self, path: str, redactor: Redactor):
        self.path = path
        self.redact = redactor
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(self, *, request_id: str, user_id: str, prompt: str, response: str, latency_ms: int,
            guardrail_flags: list[str], cache_hit: bool, tools: list[str], model: str | None,
            status: str) -> dict:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "user_id": user_id,
            "prompt": self.redact((prompt or "")[:1000]),
            "response_summary": self.redact((response or "")[:240]),
            "latency_ms": latency_ms,
            "guardrail_flags": guardrail_flags,
            "cache_hit": cache_hit,
            "tools_called": tools,
            "model": model,
            "status": status,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return record


# ---------------------------------------------------------- circuit breaker
class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half_open.
    In half_open one trial call is allowed; success closes, failure re-opens."""

    def __init__(self, threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.cooldown_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold or self.opened_at is not None:
                self.opened_at = self.clock()
