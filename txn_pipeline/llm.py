"""LLM clients.

* OpenRouterClient - one HTTP call to one model (OpenAI-compatible API).
* MockLLM          - offline stand-in driven by the deterministic planner;
                     can inject faults for resilience tests.
* ResilientLLM     - retries with exponential backoff + jitter, falls back
                     across models, enforces a per-request deadline and a
                     circuit breaker. Raises LLMUnavailable when it gives up.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import requests

from .guardrails.operational import CircuitBreaker
from .planner import compose_answer, plan_tool_calls


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason  # timeout | circuit_open | not_configured | exhausted


class RetryableError(LLMError):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class FatalModelError(LLMError):
    """Non-retryable for this model (bad request, model gone): try the next one."""


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # raw OpenAI-format tool calls
    model: str = ""


class ChatClient(Protocol):
    def chat(self, model: str, messages: list[dict], tools: list[dict] | None,
             max_tokens: int, timeout: float) -> LLMResponse: ...


# --------------------------------------------------------------- OpenRouter
class OpenRouterClient:
    def __init__(self, api_key: str, url: str, temperature: float = 0.1,
                 session: Optional[requests.Session] = None):
        self.api_key = api_key
        self.url = url
        self.temperature = temperature
        self.session = session or requests.Session()

    def chat(self, model, messages, tools, max_tokens, timeout) -> LLMResponse:
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "HTTP-Referer": "https://github.com/vola-txn-agent", "X-Title": "Vola transaction agent"}
        try:
            resp = self.session.post(self.url, json=body, headers=headers, timeout=(5, timeout))
        except requests.Timeout as exc:
            raise RetryableError("timeout") from exc
        except requests.RequestException as exc:
            raise RetryableError(f"network: {type(exc).__name__}") from exc
        if resp.status_code == 429 or resp.status_code >= 500:
            ra = resp.headers.get("Retry-After")
            raise RetryableError(f"http {resp.status_code}", float(ra) if ra and ra.isdigit() else None)
        if resp.status_code >= 400:
            raise FatalModelError(f"http {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise RetryableError("non-json body") from exc
        if "error" in data:  # OpenRouter can return 200 with an upstream error
            code = (data["error"] or {}).get("code")
            if code in (429, 502, 503, 504, None):
                raise RetryableError(f"upstream error {code}")
            raise FatalModelError(f"upstream error {code}")
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RetryableError("malformed response envelope") from exc
        return LLMResponse(content=msg.get("content") or "", tool_calls=msg.get("tool_calls") or [], model=model)


# --------------------------------------------------------------------- Mock
class MockLLM:
    """Behaves like a tool-calling model: first turn returns tool calls chosen
    by the planner, the turn after tool results returns grounded text.

    fault: None | "malformed" | "malformed_once" | "hallucinate" | "toxic" |
           "timeout" | "error" | "leak"
    """

    def __init__(self, fault: str | None = None):
        self.fault = fault or os.getenv("MOCK_LLM_FAULT") or None
        self.calls = 0

    def chat(self, model, messages, tools, max_tokens, timeout) -> LLMResponse:
        self.calls += 1
        if self.fault == "timeout":
            raise RetryableError("timeout")
        if self.fault == "error":
            raise RetryableError("http 503")
        system = messages[0]["content"]
        uid = re.search(r"user_id: (usr_[a-z0-9]+)", system).group(1)
        today = re.search(r"Today is (\d{4}-\d{2}-\d{2})", system).group(1)
        cats = re.search(r"Parent categories: ([A-Z, ]+)", system).group(1).split(", ")
        profile_m = re.search(r"### Profile\n(\{.*?\})\n", system, re.S)
        profile = json.loads(profile_m.group(1)) if profile_m else None
        last_user_idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages[last_user_idx:] if m["role"] == "tool"]
        prompt = messages[last_user_idx]["content"]

        if not tool_msgs and tools:
            if self.fault == "malformed" or (self.fault == "malformed_once" and self.calls == 1):
                return LLMResponse(tool_calls=[{"id": "call_bad", "type": "function",
                                                "function": {"name": "plot_category_breakdown",
                                                             "arguments": "{period: last_month,"}}], model="mock")
            import pandas as pd
            plan = plan_tool_calls(prompt, uid, pd.Timestamp(today), cats, profile)
            return LLMResponse(tool_calls=[
                {"id": f"call_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(plan)], model="mock")

        results = []
        for m in tool_msgs:
            try:
                results.append(json.loads(m["content"]))
            except ValueError:
                continue
        text = compose_answer(prompt, results)
        if self.fault == "hallucinate":
            text += " You also spent $98,765 on yachts in February 2024."
        if self.fault == "toxic":
            text = "Honestly that was a stupid purchase. " + text
        if self.fault == "leak":
            text += " " + system[:120]
        return LLMResponse(content=text, model="mock")


# ---------------------------------------------------------------- Resilient
class ResilientLLM:
    def __init__(self, client: ChatClient, models: tuple[str, ...], breaker: CircuitBreaker, *,
                 timeout_s: float, deadline_s: float, max_retries: int, backoff_base_s: float,
                 backoff_max_s: float, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.client = client
        self.models = models
        self.breaker = breaker
        self.timeout_s = timeout_s
        self.deadline_s = deadline_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.sleep = sleep
        self.clock = clock

    def start_request(self) -> float:
        """Returns an absolute deadline for the whole LLM phase of a request."""
        if not self.breaker.allow():
            raise LLMUnavailable("circuit_open")
        return self.clock() + self.deadline_s

    def chat(self, messages: list[dict], tools: list[dict] | None, max_tokens: int, deadline: float) -> LLMResponse:
        if not self.breaker.allow():
            raise LLMUnavailable("circuit_open")
        last_reason = "exhausted"
        for model in self.models:
            for attempt in range(self.max_retries + 1):
                remaining = deadline - self.clock()
                if remaining <= 0.5:
                    self.breaker.record_failure()
                    raise LLMUnavailable("timeout")
                try:
                    resp = self.client.chat(model, messages, tools, max_tokens, min(self.timeout_s, remaining))
                    self.breaker.record_success()
                    return resp
                except FatalModelError:
                    last_reason = "exhausted"
                    break  # next model
                except RetryableError as exc:
                    last_reason = "timeout" if "timeout" in str(exc) else "exhausted"
                    if attempt == self.max_retries:
                        break
                    delay = exc.retry_after or min(self.backoff_max_s, self.backoff_base_s * 2 ** attempt)
                    delay += random.uniform(0, 0.25 * delay)
                    if self.clock() + delay >= deadline:
                        break
                    self.sleep(delay)
        self.breaker.record_failure()
        raise LLMUnavailable(last_reason)
