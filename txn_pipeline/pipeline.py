"""TransactionRAGPipeline: user_id + prompt -> grounded analysis + charts.

Stages
  1. Input & user fetch   validate user_id, input guardrails, scope rows to the
                          user, load profile from cache or compute + cache it.
  2. Context assembly     rules, columns, profile, few-shot history, viz state.
  3. LLM + tool dispatch  model answers and/or calls tools; we validate and run
                          them on this user's rows only. Malformed -> retry once.
  4. Compose              output guardrails, chart paths, cache + audit update.
Any failure degrades to deterministic DataFrame answers; nothing raises out.
"""
from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from typing import Optional

import pandas as pd

from .cache import UserContextCache
from .config import Settings
from .data import USER_ID_RE, TransactionStore, UserData
from .guardrails import (REFUSALS, AuditLogger, CircuitBreaker, InputGuard, OutputGuard, Redactor,
                         TokenBudget, estimate_tokens)
from .llm import (LLMUnavailable, MockLLM, OpenRouterClient, ResilientLLM, ChatClient)
from .operations import build_profile, detect_category, period_summary
from .periods import parse_period_from_text, resolve_period
from .planner import compose_answer, plan_tool_calls
from .prompts import build_messages
from .tools import CHART_TOOLS, ToolExecutor, tool_schemas


class MalformedLLMOutput(Exception):
    pass


class TransactionRAGPipeline:
    def __init__(self, df: pd.DataFrame, settings: Optional[Settings] = None,
                 llm_client: Optional[ChatClient] = None, clock=time.monotonic, sleep=time.sleep):
        self.s = settings or Settings.from_env()
        self.store = TransactionStore(df)
        self.categories = self.store.parent_categories()
        self.chart_categories = [c for c in self.categories if c != "INCOME"]
        self.cache = UserContextCache(self.s, clock=clock)
        self.input_guard = InputGuard(self.store, self.s.max_prompt_chars)
        names = self.store.user_names()
        others = {}
        for uid in names:
            terms = [o for o in names if o != uid]
            for o, n in names.items():
                if o != uid:
                    terms += [n] + [p for p in n.split() if len(p) > 2]
            others[uid] = terms
        self.canary = f"VOLA-CANARY-{secrets.token_hex(4)}"
        self.output_guard = OutputGuard(others, self.canary)
        self.redactor = Redactor(list(names.values()), self.store.merchant_names())
        self.audit = AuditLogger(self.s.audit_log_path, self.redactor)
        self.budget = TokenBudget(self.s.token_budget, self.s.max_output_tokens)
        self.breaker = CircuitBreaker(self.s.breaker_threshold, self.s.breaker_cooldown_s, clock)
        self.llm_configured = True
        if llm_client is None:
            if self.s.mock_llm:
                llm_client = MockLLM()
            elif os.getenv("OPENROUTER_API_KEY"):
                llm_client = OpenRouterClient(os.environ["OPENROUTER_API_KEY"], self.s.openrouter_url,
                                              self.s.temperature)
            else:
                self.llm_configured = False
        self.llm = ResilientLLM(llm_client, self.s.models if not isinstance(llm_client, MockLLM) else ("mock",),
                                self.breaker, timeout_s=self.s.llm_timeout_s, deadline_s=self.s.request_deadline_s,
                                max_retries=self.s.max_retries_per_model, backoff_base_s=self.s.backoff_base_s,
                                backoff_max_s=self.s.backoff_max_s, sleep=sleep, clock=clock) if llm_client else None
        self.tools = tool_schemas(self.chart_categories)
        self.tools_tokens = estimate_tokens(json.dumps(self.tools))
        self._period_labels = {k: resolve_period(k, self.store.today, self.store.data_start).human
                               for k in ("last_month", "last_3_months", "last_6_months")}

    # ================================================================= public
    def run(self, user_id: str, prompt: str) -> dict:
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        ctx = {"flags": [], "warnings": [], "tools": [], "model": None, "cache_hit": False}
        try:
            result = self._run(user_id, prompt, ctx)
            status = "error" if result.get("error") else ("blocked" if result.get("blocked") else "ok")
        except Exception as exc:  # last line of defence: never a stack trace
            ctx["flags"].append(f"internal_error:{type(exc).__name__}")
            result = self._result(None, "Sorry, something went wrong on our side. Please try again in a moment.",
                                  ctx, error={"code": "INTERNAL_ERROR", "message": "Unexpected error"})
            status = "error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["request_id"] = request_id
        safe_uid = user_id if isinstance(user_id, str) and USER_ID_RE.match(user_id) else "invalid"
        self.audit.log(request_id=request_id, user_id=safe_uid, prompt=prompt if isinstance(prompt, str) else "",
                       response=result["response"], latency_ms=result["latency_ms"],
                       guardrail_flags=result["guardrail_flags"], cache_hit=result["cache_hit"],
                       tools=ctx["tools"], model=ctx["model"], status=status)
        result.pop("blocked", None)
        return result

    def invalidate_user(self, user_id: str) -> None:
        self.cache.invalidate_user(user_id)

    # ============================================================== internals
    def _result(self, user_name, response, ctx, data_summary=None, visualizations=None, error=None, blocked=False):
        out = {
            "user_name": user_name,
            "response": response,
            "data_summary": data_summary or {},
            "visualizations": visualizations or [],
            "cache_hit": ctx["cache_hit"],
            "latency_ms": 0,
            "guardrail_flags": list(dict.fromkeys(ctx["flags"])),
            "warnings": ctx["warnings"],
            "error": error,
        }
        if blocked:
            out["blocked"] = True
        return out

    def _run(self, user_id: str, prompt: str, ctx: dict) -> dict:
        # ---- 1. user validation ---------------------------------------------
        if not isinstance(user_id, str) or not USER_ID_RE.match(user_id.strip()):
            ctx["flags"].append("invalid_user_id")
            return self._result(None, "That user id isn't valid. Please check it and try again.", ctx,
                                error={"code": "INVALID_USER_ID", "message": "user_id must look like usr_xxxxxxxx"})
        user_id = user_id.strip()
        if not self.store.has_user(user_id):
            ctx["flags"].append("unknown_user_id")
            return self._result(None, "We couldn't find an account for that user id.", ctx,
                                error={"code": "USER_NOT_FOUND", "message": "No transactions for this user_id"})
        user = self.store.user_data(user_id)  # the ONLY rows this request can touch

        # ---- input guardrails ------------------------------------------------
        check = self.input_guard.check(user_id, prompt)
        ctx["flags"] += check.flags
        ctx["warnings"] += check.warnings
        if not check.allowed:
            return self._result(user.user_name, check.refusal, ctx, blocked=True)
        prompt = check.prompt

        # ---- profile (cache) -------------------------------------------------
        profile = self.cache.get_profile(user_id, self.store.version)
        if profile is None:
            profile = build_profile(user)
            self.cache.set_profile(user_id, profile, self.store.version)
        else:
            ctx["cache_hit"] = True
        history = self.cache.get_history(user_id)
        viz_state = self.cache.get_viz_state(user_id)

        # ---- deterministic baseline for the asked period ----------------------
        period_key = parse_period_from_text(prompt, user.today)
        category = detect_category(prompt, self.categories)
        try:
            period = resolve_period(period_key or "last_3_months", user.today, user.data_start)
        except ValueError:
            period = resolve_period("last_3_months", user.today, user.data_start)
        baseline = period_summary(user, period, category)
        if period_key and baseline["transaction_count"] == 0:
            # Empty result: explain + suggest, no LLM call needed (and nothing to hallucinate).
            ctx["flags"].append("empty_result")
            summary = {"baseline": baseline}
            self._remember(user_id, prompt, [], baseline["message"], viz_state)
            return self._result(user.user_name, baseline["message"], ctx, data_summary=summary)

        # ---- 2-3. LLM loop (or deterministic fallback) -------------------------
        executor = ToolExecutor(user, self.s.output_dir, self.chart_categories)
        results: list[dict] = []
        text = ""
        try:
            if self.llm is None:
                raise LLMUnavailable("not_configured")
            text, results = self._agent_loop(user, prompt, profile, history, viz_state, executor, ctx)
        except LLMUnavailable as exc:
            ctx["flags"].append(f"llm_fallback:{exc.reason}")
            text, results = self._deterministic(user, prompt, profile, executor, results)
        except MalformedLLMOutput:
            ctx["flags"].append("llm_fallback:malformed_output")
            text, results = self._deterministic(user, prompt, profile, executor, results)
        ctx["flags"] += executor.flags
        ctx["tools"] = [c["tool"] for c in executor.calls]

        # ---- 4. output guardrails -------------------------------------------
        facts = {"profile": profile, "baseline": baseline, "periods": self._period_labels,
                 "tool_results": [{k: v for k, v in r.items() if k != "path"} for r in results]}
        empty_msgs = [r.get("message", "") for r in results if r.get("ok") and r.get("empty")]
        thin = 0 < baseline["transaction_count"] < 3
        out = self.output_guard.check(user_id, text, facts, prompt, data_insufficient=thin,
                                      empty_messages=empty_msgs)
        ctx["flags"] += out.flags
        if out.blocked or not out.text:
            if not results:
                _, results = self._deterministic(user, prompt, profile, executor, results)
            text = compose_answer(prompt, results)
            ctx["flags"].append("response_replaced_with_grounded_summary")
        else:
            text = out.text

        visualizations = list(dict.fromkeys(r["path"] for r in results if r.get("ok") and r.get("path")))
        data_summary = {"baseline": baseline,
                        "tool_results": [{k: v for k, v in r.items() if k not in ("path",)} for r in results]}
        self._remember(user_id, prompt, executor.calls, text, viz_state)
        return self._result(user.user_name, text, ctx, data_summary=data_summary, visualizations=visualizations)

    def _remember(self, user_id, prompt, calls, text, viz_state):
        first = text.split("\n")[0]
        self.cache.append_history(user_id, prompt, [{"tool": c["tool"], "args": c["args"]} for c in calls],
                                  first[:200])
        charts = [c for c in calls if c["tool"] in CHART_TOOLS and not c["empty"]]
        if charts:
            last = charts[-1]
            viz_state = {"last_chart": last["tool"], "params": last["args"],
                         "period": last["args"].get("period") or f"last_{last['args'].get('months', 6)}_months",
                         "charts_last_turn": [c["tool"] for c in charts]}
            self.cache.set_viz_state(user_id, viz_state)

    def _deterministic(self, user: UserData, prompt, profile, executor: ToolExecutor, results):
        if not results:
            for name, args in plan_tool_calls(prompt, user.user_id, user.today, self.chart_categories, profile):
                results.append(executor.execute(name, args))
        return compose_answer(prompt, results), results

    def _agent_loop(self, user, prompt, profile, history, viz_state, executor, ctx):
        messages = build_messages(
            user_id=user.user_id, user_name=user.user_name if self.s.send_name_to_llm else None,
            today=user.today, periods={k: resolve_period(k, user.today, user.data_start).human
                                       for k in ("last_month", "last_3_months", "last_6_months")},
            data_start=user.data_start, categories=self.categories, profile=profile, history=history,
            viz_state=viz_state, prompt=prompt, canary=self.canary)
        deadline = self.llm.start_request()
        results: list[dict] = []
        retried_malformed = False

        def call(msgs, tools):
            trimmed, did = self.budget.trim(msgs, self.tools_tokens if tools else 0)
            if did:
                ctx["flags"].append("context_trimmed_to_token_budget")
            resp = self.llm.chat(trimmed, tools, self.s.max_output_tokens, deadline)
            ctx["model"] = resp.model
            return resp

        rounds = 0
        while True:
            use_tools = rounds < self.s.max_tool_rounds
            resp = call(messages, self.tools if use_tools else None)
            if not resp.tool_calls or not use_tools:
                return resp.content or "", results
            try:
                parsed = [self._parse_call(c) for c in resp.tool_calls]
            except MalformedLLMOutput:
                if retried_malformed:
                    raise
                retried_malformed = True
                ctx["flags"].append("malformed_llm_output_retried")
                messages = messages + [{"role": "user", "content":
                                        "Your last tool call had invalid JSON arguments. Call the tools again "
                                        "with a valid JSON object for arguments."}]
                continue
            messages = messages + [{"role": "assistant", "content": resp.content or "",
                                    "tool_calls": [{"id": cid, "type": "function",
                                                    "function": {"name": n, "arguments": json.dumps(a)}}
                                                   for cid, n, a in parsed]}]
            for cid, name, args in parsed:
                r = executor.execute(name, args)
                results.append(r)
                messages.append({"role": "tool", "tool_call_id": cid, "content": executor.to_message_content(r)})
            rounds += 1

    @staticmethod
    def _parse_call(call: dict) -> tuple[str, str, dict]:
        try:
            fn = call["function"]
            name = fn["name"]
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or not isinstance(name, str):
                raise ValueError
            return call.get("id") or f"call_{uuid.uuid4().hex[:6]}", name, args
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedLLMOutput(str(exc)) from exc
