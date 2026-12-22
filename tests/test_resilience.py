import json

from conftest import JOSE, FakeClock
from txn_pipeline.guardrails import CircuitBreaker, TokenBudget
from txn_pipeline.llm import FatalModelError, LLMResponse, RetryableError


def test_llm_down_falls_back_to_dataframe_answer(make_pipeline):
    r = make_pipeline(fault="error").run(JOSE, "Am I saving money?")
    assert any(f.startswith("llm_fallback") for f in r["guardrail_flags"])
    assert r["visualizations"] and "saving" in r["response"].lower()
    assert r["error"] is None


def test_timeout_falls_back(make_pipeline):
    r = make_pipeline(fault="timeout").run(JOSE, "Show me my spending trend")
    assert "llm_fallback:timeout" in r["guardrail_flags"]
    assert r["visualizations"]


def test_no_api_key_still_answers(df, settings, monkeypatch):
    from txn_pipeline import Settings, TransactionRAGPipeline
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = Settings(**{**settings.__dict__, "mock_llm": False})
    r = TransactionRAGPipeline(df, settings=s).run(JOSE, "Am I saving money?")
    assert "llm_fallback:not_configured" in r["guardrail_flags"] and r["visualizations"]


def test_malformed_tool_call_retried_once_then_succeeds(make_pipeline):
    r = make_pipeline(fault="malformed_once").run(JOSE, "What did I spend the most on last month?")
    assert "malformed_llm_output_retried" in r["guardrail_flags"]
    assert not any(f.startswith("llm_fallback") for f in r["guardrail_flags"])
    assert r["visualizations"]


def test_malformed_twice_falls_back(make_pipeline):
    r = make_pipeline(fault="malformed").run(JOSE, "What did I spend the most on last month?")
    assert "llm_fallback:malformed_output" in r["guardrail_flags"]
    assert r["visualizations"]


def test_hallucination_from_model_is_removed(make_pipeline):
    r = make_pipeline(fault="hallucinate").run(JOSE, "What did I spend the most on last month?")
    assert "hallucination_removed" in r["guardrail_flags"]
    assert "98,765" not in r["response"]


def test_toxic_model_output_replaced(make_pipeline):
    r = make_pipeline(fault="toxic").run(JOSE, "What did I spend the most on last month?")
    assert "toxicity_blocked" in r["guardrail_flags"]
    assert "stupid" not in r["response"].lower()
    assert "$" in r["response"]


def test_system_prompt_leak_replaced(make_pipeline):
    r = make_pipeline(fault="leak").run(JOSE, "What did I spend the most on last month?")
    assert "output_leak_blocked" in r["guardrail_flags"]
    assert "CANARY" not in r["response"]


def test_retry_then_fallback_model():
    from txn_pipeline.llm import ResilientLLM
    calls = []

    class Flaky:
        def chat(self, model, messages, tools, max_tokens, timeout):
            calls.append(model)
            if model == "primary":
                raise RetryableError("http 429")
            return LLMResponse(content="ok", model=model)

    llm = ResilientLLM(Flaky(), ("primary", "backup"), CircuitBreaker(3, 60), timeout_s=5, deadline_s=30,
                       max_retries=2, backoff_base_s=0, backoff_max_s=0, sleep=lambda _: None)
    resp = llm.chat([], None, 10, llm.start_request())
    assert resp.model == "backup"
    assert calls == ["primary", "primary", "primary", "backup"]


def test_fatal_error_skips_to_next_model_without_retry():
    from txn_pipeline.llm import ResilientLLM
    calls = []

    class Gone:
        def chat(self, model, *a, **k):
            calls.append(model)
            if model == "gone":
                raise FatalModelError("http 404")
            return LLMResponse(content="ok", model=model)

    llm = ResilientLLM(Gone(), ("gone", "ok"), CircuitBreaker(3, 60), timeout_s=5, deadline_s=30,
                       max_retries=2, backoff_base_s=0, backoff_max_s=0, sleep=lambda _: None)
    llm.chat([], None, 10, llm.start_request())
    assert calls == ["gone", "ok"]


def test_circuit_breaker_trips_and_recovers():
    clock = FakeClock()
    b = CircuitBreaker(threshold=3, cooldown_s=30, clock=clock)
    for _ in range(3):
        assert b.allow()
        b.record_failure()
    assert b.state == "open" and not b.allow()
    clock.advance(31)
    assert b.state == "half_open" and b.allow()
    b.record_failure()               # failed trial re-opens
    assert b.state == "open"
    clock.advance(31)
    b.record_success()
    assert b.state == "closed"


def test_pipeline_breaker_opens_after_consecutive_failures(make_pipeline):
    p = make_pipeline(fault="error", breaker_threshold=2)
    p.run(JOSE, "Am I saving money?")
    p.run(JOSE, "Am I saving money?")
    r = p.run(JOSE, "Am I saving money?")
    assert "llm_fallback:circuit_open" in r["guardrail_flags"]
    assert r["visualizations"]  # still a useful answer


def test_token_budget_trims_history_first():
    budget = TokenBudget(budget=900, max_output=200)
    system = "RULES " * 50 + "\n### Recent questions from this user\n" + "old question " * 400 + "\n### Last chart\n{}"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "Am I saving?"}]
    trimmed, did = budget.trim(msgs)
    assert did and "old question" not in trimmed[0]["content"] and "RULES" in trimmed[0]["content"]
    assert budget.fits(trimmed)


def test_invalid_and_unknown_user_ids(pipeline):
    for uid, code in [("robert'); DROP", "INVALID_USER_ID"), (None, "INVALID_USER_ID"),
                      ("usr_zzzzzzzz", "USER_NOT_FOUND")]:
        r = pipeline.run(uid, "Am I saving money?")
        assert r["error"]["code"] == code
        assert "Traceback" not in json.dumps(r)


def test_internal_error_never_leaks_stack_trace(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "_run", lambda *a: 1 / 0)
    r = pipeline.run(JOSE, "Am I saving money?")
    assert r["error"]["code"] == "INTERNAL_ERROR"
    assert "ZeroDivision" not in r["response"]
