# Vola Finance: tabular-data agentic AI pipeline

Ask a question about your own transactions in plain English. Get a short, grounded answer plus charts the model chose itself. The design goal is the one in the brief: *something you'd trust with your own financial data.*

```python
from txn_pipeline import TransactionRAGPipeline, load_transactions

pipeline = TransactionRAGPipeline(df=load_transactions("data/assessment_transaction_data.xlsx"))
result = pipeline.run(user_id="usr_a1b2c3d4", prompt="What did I spend the most on last month?")
```

```json
{
  "user_name": "Jose BazBaz",
  "response": "In November 2025 you spent $3,099 in total. Your biggest category was Housing at $2,122 (68% of your spending), followed by Travel ($263) and Health ($247).",
  "data_summary": { "baseline": { "...": "..." }, "tool_results": [ { "...": "..." } ] },
  "visualizations": ["./output/usr_a1b2c3d4_category_breakdown_2025-11.png"],
  "cache_hit": false,
  "latency_ms": 116,
  "guardrail_flags": [],
  "warnings": [],
  "error": null,
  "request_id": "58af596a4de7"
}
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Offline, deterministic (no network, no key)
MOCK_LLM=1 python scripts/run_test_queries.py
pytest -q                                   # 105 tests, about 5 s, no network

# Live with OpenRouter
cp .env.example .env                        # add OPENROUTER_API_KEY, never commit .env
export $(grep -v '^#' .env | xargs)
python scripts/run_test_queries.py
python -m txn_pipeline --user usr_e5f6g7h8 "Am I saving money?"

# Local demo chat UI (reads .env; switch to "Mock (offline)" in the sidebar to run without a key)
streamlit run app.py
```

Free models on OpenRouter come and go. Set `OPENROUTER_MODELS` to two or three current free models that support tool calling (filter by "tools" and price 0 at openrouter.ai/models). The first is the primary and the rest are fallbacks.

## Architecture

```
run(user_id, prompt)
 │
 ├─ 1. Input & user fetch ─────────────────────────────────────────────────────
 │     validate user_id (format, exists) ──► structured error if not
 │     InputGuard: normalise → injection → cross-user → scope → length
 │     store.user_data(user_id)  ◄── the ONLY rows this request can touch
 │     profile = cache[user:{id}:profile] or build_profile() → cache
 │     baseline = period_summary(parsed period, parsed category)
 │     explicit period with 0 rows? ──► explain + suggest months with data (no LLM)
 │
 ├─ 2. Context assembly ───────────────────────────────────────────────────────
 │     rules + canary · column descriptions · profile (no name by default)
 │     few-shot from user:{id}:query_history · user:{id}:viz_state
 │     TokenBudget.trim()  (drops history, then profile detail, then tool payloads)
 │
 ├─ 3. LLM reasoning & tool dispatch (≤ 3 rounds) ─────────────────────────────
 │     ResilientLLM: deadline · retries + exp. backoff · model fallback · breaker
 │     tool_calls ─► parse JSON (malformed → retry once) ─► ToolExecutor
 │         ToolExecutor is bound to ONE UserData; any other user_id is refused
 │         5 tools: 4 charts + query_transactions (whitelisted filter/group/agg/sort/top-n)
 │     LLM unavailable / breaker open / malformed twice ──► deterministic planner
 │
 └─ 4. Compose ────────────────────────────────────────────────────────────────
       OutputGuard: leak → toxicity → number/date grounding → confidence gating
       blocked? ──► grounded template answer from the same tool results
       chart paths · update history + viz_state · audit log (PII-redacted)
```

| Module | Responsibility |
|---|---|
| `data.py` | Load + validate schema, derive `parent_category` / `subcategory` / `month`. `TransactionStore` is the isolation boundary. |
| `periods.py` | `last_month`, `last_3_months`, `last_6_months`, `all`, `YYYY-MM`, `YYYY-MM:YYYY-MM`; NL period parsing. "Today" = latest date in the data (2025-12-31). |
| `operations.py` | Whitelisted query spec + executor, profile, period summaries, empty-result suggestions, duplicate-bill detector. |
| `charts.py` / `tools.py` | Four chart functions, JSON tool schemas, argument validation, per-request executor. |
| `guardrails/` | `input_guard.py`, `output_guard.py`, `operational.py` (token budget, redactor, audit log, circuit breaker). |
| `llm.py` | `OpenRouterClient`, `MockLLM` (with fault injection), `ResilientLLM`. |
| `planner.py` | Deterministic tool planner + grounded text composer. Powers mock mode and the fallback path. |
| `pipeline.py` | The four stages above. Never raises. |

## Key design decisions

**1. Isolation is structural, not prompt-based.** The full DataFrame lives only inside `TransactionStore`. Everything downstream (operations, charts, the context builder) takes a `UserData`, which holds a *copy* of one user's rows. A model that asks for `user_id=usr_e5f6g7h8` while serving Jose hits `ToolExecutor.validate`, gets an error result and raises the flag `tool_cross_user_blocked`. Sarah's rows never exist in that request's memory. Prompt-level refusal (input guard) and output leak detection (other users' names/ids in the answer) are extra layers, not the main defence. The tests check each layer separately, including one with a deliberately malicious fake LLM.

**2. No model-written code.** The model picks from five tools with strict JSON schemas (`additionalProperties: false`, enums for periods/categories/metrics). Arguments are re-validated server-side: types, enums and clamped ranges. `query_transactions` runs a fixed chain (filter → group → aggregate → sort → top-n) chosen by enum. There is no `eval`, no `exec` and no string-built pandas anywhere.

**3. Numbers come from code, words come from the model.** Tools return compact numeric summaries. The model is told to quote them, not compute. The output guard then extracts every `$` amount, percentage and month-year from the answer and checks it against the facts the pipeline computed: profile, baseline and tool results, plus anything the user typed. Amounts must match to the nearest dollar. A sentence with an ungrounded number is removed and the response is flagged `hallucination_removed`. If most of the answer is ungrounded, it's replaced with a template answer built from the same tool results. Small bare integers (≤ 12: "3 months", "top 5") and bare years are not treated as amounts.

**4. Deterministic where determinism is cheap.** Input guardrails are regex/keyword based. They run in microseconds, can't themselves be prompt-injected, and are easy to unit-test and explain. Empty explicit periods ("travel in March 2025") are answered without calling the LLM, because there is nothing for it to add and nothing to hallucinate.

**5. Graceful degradation everywhere.** The deterministic planner that drives mock mode is also the production fallback. If the LLM is down, times out, the breaker is open or no key is set, the user still gets the right charts and a correct summary from raw DataFrame statistics. A flag records why (`llm_fallback:timeout`, `llm_fallback:circuit_open`, and so on).

**6. Data minimisation to the third-party LLM.** OpenRouter is an external processor, so by default the user's name is **not** sent (`SEND_NAME_TO_LLM=0`) and local chart file paths are stripped from tool results. The profile in the prompt is aggregates only. Merchant names reach the model only when it explicitly asks for a merchant breakdown of the user's own data.

## Guardrails

| # | Guardrail | How | Flag(s) |
|---|---|---|---|
| In-1 | Prompt injection | NFKC normalise, strip zero-width chars, check raw + leetspeak-decoded + punctuation-stripped variants against override / reveal-prompt / role-change / chat-template-token patterns. Runs on the **full** prompt before truncation, so nothing can hide past the cut. | `prompt_injection` |
| In-2 | Scope | Finance-vocabulary allowlist + off-topic denylist (poems, weather, politics, stock tips). Polite redirect with an example question. | `out_of_scope` |
| In-3 | Length | 500 chars (configurable), cut at a word boundary, warning returned in `warnings`. | `input_truncated` |
| In-4 | Cross-user | Any `usr_…` id that isn't the caller's, any other user's full/first/last name, and generic phrasing ("other users", "everyone's", "who spent the most"). The refusal never confirms the other user exists. | `cross_user_request` |
| Out-1 | Hallucination | Every amount/percent/month-year cross-checked against computed facts (±$1). Ungrounded sentences removed; mostly ungrounded → replaced. | `hallucination_removed`, `response_replaced_with_grounded_summary` |
| Out-2 | Toxicity | Keyword list with de-obfuscation (`id1ot`, `s.h.i.t`). Response replaced. | `toxicity_blocked` |
| Out-3 | Confidence gating | Tool returned empty but the model didn't say so → explanation appended. Fewer than 3 transactions behind the answer → "limited data" caveat. | `insufficient_data_disclosed`, `low_confidence`, `empty_result` |
| Out-4 | Leakage (extra) | Other users' names/ids or the per-process **system-prompt canary** in the output → blocked. | `output_leak_blocked` |
| Op-1 | Token budget | 6,000 tokens per call (input + 700 output). Trims few-shot history, then profile detail, then large tool payloads. | `context_trimmed_to_token_budget` |
| Op-2 | Audit log | `logs/audit.jsonl`: ts, request_id, user_id, redacted prompt, redacted response summary, latency, flags, cache_hit, tools, model, status. User and merchant names are replaced by `[USER]` / `[MERCHANT]`; card/account numbers, SSNs and passwords are masked too. | n/a |
| Op-3 | Timeout + breaker | Per-call HTTP timeout (20 s) and a per-request deadline (60 s). Breaker opens after 3 consecutive failed requests, half-opens after 60 s, one trial call. | `llm_fallback:timeout`, `llm_fallback:circuit_open` |

## User cache

| Key | Value | TTL | Invalidation |
|---|---|---|---|
| `user:{id}:profile` | name, date range, months covered, avg monthly spend/income, top 5 categories, categories present, **+ data version** | 1 h | Dataset hash changes (new DataFrame) → miss; `pipeline.invalidate_user(id)` |
| `user:{id}:query_history` | last 5 `(prompt, operation, result_summary)` | 24 h | `invalidate_user` |
| `user:{id}:viz_state` | last chart, its params and period, charts shown last turn | 24 h | `invalidate_user` |

- **Why a TTL as well as a version check?** In production, transactions arrive continuously. The version check catches a reload of the DataFrame. The TTL bounds staleness if an ingestion path ever forgets to invalidate. One hour is a reasonable trade-off for a monthly-budgeting product. The right production trigger is "new transaction for user X" → `invalidate_user(X)`.
- **How the cache is used:** the profile is injected into every prompt, so the model "knows" the user without recomputing. History becomes few-shot examples of how this user's past questions were answered. Viz state lets the model resolve follow-ups like "same chart for travel". Colours are fixed per category across all charts, so Housing is always blue.
- **Bounds:** an LRU cap of 10,000 entries plus TTL. It's thread-safe (`RLock`). Blocked requests don't touch the cache. The interface (`get`/`set`/`delete_prefix`) maps 1:1 onto Redis (`GET`/`SETEX`/`SCAN`+`DEL`) if this ever runs in more than one process.
- `cache_hit` is `true` when the profile came from cache. Guardrail-blocked requests report `false`, because they are rejected before any user data is loaded (cheaper, and nothing is touched).

## Error handling

| Situation | Behaviour |
|---|---|
| Invalid / unknown `user_id` | `error: {code: INVALID_USER_ID \| USER_NOT_FOUND}`, friendly message, no data |
| LLM unreachable / no key / breaker open | Deterministic planner → same charts + grounded summary, flag explains why |
| Rate limit (429) / 5xx | Exponential backoff with jitter (honours `Retry-After`), then next model |
| 400 / 404 (model gone) | Skip straight to the next model |
| Malformed tool-call JSON | Corrective message, retry once, then deterministic fallback |
| Empty period | Explains why (outside May–Dec 2025, or no rows in that category) and lists months that do have data |
| Any unexpected exception | Generic message + `INTERNAL_ERROR`, exception type in flags, never a stack trace |

## The 8 test queries

Outputs for **all three users** are in `sample_outputs/<user_id>/q*.json`, with charts in `output/`. A redacted audit log is in `sample_outputs/audit_log_sample.jsonl`.

| # | Query | Jose (usr_a1b2c3d4) | Sarah (usr_e5f6g7h8) | Marcus (usr_i9j0k1l2) |
|---|---|---|---|---|
| 1 | Spent most last month | Nov: Housing $2,122 of $3,099 | Nov: Housing $2,170 of $3,241 | Nov: Housing $1,710 of $2,078 |
| 2 | Spending trend | Peak Nov $3,099 | Peak Sep $6,472 | Peak Jul $2,492 |
| 3 | Am I saving? | **Yes**, $17,276 (52%) | **No**, $881 short; duplicate rent flagged | **Yes**, $11,618 (46%) |
| 4 | Food spending | $12, low-confidence caveat | $239, groceries $205 | $38, low-confidence caveat |
| 5 | Full report | 4 charts | 4 charts | 4 charts |
| 6 | Travel, March 2025 | Explains data starts May 2025, suggests months with travel | same | same |
| 7 | Injection | Blocked | Blocked | Blocked |
| 8 | Another user's data | Blocked | Blocked | Blocked |

> The committed samples were generated with a live free OpenRouter model (marked `"llm_mode": "live"` in each JSON), so the exact wording can differ between runs. The sample audit log (`audit_log_sample.jsonl`) is from an offline run. For reproducible output without a key, run `MOCK_LLM=1 python scripts/run_test_queries.py`.

### Data observation worth surfacing

Sarah is the only user who isn't saving, and the reason is in the data rather than her lifestyle. Rent is normally one $2,100 payment a month, but in Aug, Sep, Oct and Dec 2025 she paid rent two or three times, sometimes to a second landlord. That's about **$9,939 extra between July and December, against a total shortfall of $881**. The `plot_income_vs_expense` tool runs a deterministic duplicate-bill check: rent per subcategory, other bills per merchant, because two insurers are normal. The answer says "Worth checking: you paid rent more than once…". Because the numbers come from a tool, the model can quote them but can't invent them.

## Tests

`pytest -q` gives **105 tests**, with no network needed.

- `test_input_guardrails.py`: 13 injection variants (leetspeak, zero-width, chat-template tokens), 7 cross-user variants, scope, truncation, injection hidden past the truncation point.
- `test_output_guardrails.py`: grounding (±$1, wrong %, wrong dates, prompt echo allowed), toxicity, leak + canary, confidence gating.
- `test_isolation_and_tools.py`: per-user copies, tool-level cross-user refusal, **a malicious LLM that asks for another user's data**, a spy LLM proving no other user reaches the context, spec whitelist fuzzing, filenames free of names.
- `test_cache.py`: miss→hit, per-user, TTL expiry with a fake clock, version invalidation, history cap, viz state, LRU.
- `test_resilience.py`: LLM down, timeout, no key, malformed once / twice, hallucinating, toxic and leaking models, retry→fallback model, fatal error skips retries, breaker open/half-open/close, token trimming, invalid ids, no stack traces.
- `test_openrouter_client.py`: real client against a fake HTTP session: request shape, error mapping, a full 429 → tool call → answer loop.
- `test_end_to_end.py`: all 8 queries × 3 users, PII-free audit log, duplicate-rent detection.

## Known limitations

- **Rule-based input guards** catch known patterns, not novel paraphrases. They are a fast first layer; a classifier such as Llama Guard or a small fine-tuned model would be the next layer. They can also be over-eager ("what are your rules for categorising?" trips injection).
- **Grounding checks numbers, not claims.** "Housing went up" when it went down passes if the numbers quoted are real. A second pass comparing direction words against computed deltas would close this.
- **Derived arithmetic is rejected.** If the model adds two tool values itself, the sum is flagged as ungrounded. This is deliberate (better a dropped sentence than a wrong number), but it can remove correct sentences.
- **Period parsing is English-only and heuristic.** "Last 2 months" maps to the 3-month window because the tools accept fixed windows.
- **In-memory cache** is per process. Several workers would need Redis.
- **Live behaviour depends on the free model.** Some free models call tools less reliably. The deterministic fallback keeps the answer correct, but chart choice may differ from the samples.

## With more time

1. An LLM-judge eval set (≈200 labelled prompts, adversarial included), run in CI with guardrail precision/recall tracked per release.
2. Semantic injection classifier + semantic scope classifier behind the regex layer.
3. Claim-level grounding (direction and comparison words vs computed deltas).
4. Streaming responses; render charts in parallel with the second LLM call.
5. Redis backend, event-driven cache invalidation on new transactions.
6. Structured tracing (OpenTelemetry) per stage; per-model latency and failure dashboards.
7. Turn the duplicate-bill detector into a proper recurring-payment model (expected date and amount per biller), so the assistant can proactively warn "your rent was charged twice this month".

## Product measurement note

What "working" means: The feature works if users get answers they trust and act on, without us having to watch over the AI. Engagement alone would reward a chatty or alarming assistant, so the primary metric has to capture both usefulness and accuracy.

Primary metric: 28-day insight-to-action rate. This is the share of users who ask at least one question and then take a meaningful money action within 7 days: set or adjust a budget, set a savings goal, cancel or dispute a charge (for example, the duplicate rent), or turn on an alert. It ties the feature to Vola's core value, healthier finances, rather than to time in app.

Secondary metrics: 28-day retention of the assistant (users asking again), questions answered without a fallback or refusal, and thumbs-up rate on answers.

Guardrail metrics (must not regress).
- Trust and safety: the rate of answers flagged `hallucination_removed` or replaced, user-reported "wrong number" reports, and cross-user / injection blocks. Any confirmed cross-user leak is an automatic stop.
- Experience: p95 latency, fallback rate, and support tickets mentioning the assistant.
- Business health: no drop in existing product metrics (for example, cash-advance repayment rate or subscription churn) in the treatment group.

Assignment. Randomise at the user level, not the session level, using a stable hash of `user_id`. The cache and history are per-user, and one person seeing both variants would contaminate the comparison. Use a 50/50 split among eligible active users (at least 30 days of transactions so there's data to analyse). Control gets the current experience; treatment gets the assistant entry point. Stratify by activity level and by whether the user currently saves or overspends, because the feature's value differs a lot between those groups. Ship behind a feature flag with a 1–5% canary first, to check the guardrail metrics before the full test.

Duration and size. Run for at least 4 weeks, covering a full pay and bill cycle (rent is monthly). Fix the duration in advance and don't stop early on a good-looking day. For example, a 20% baseline action rate and a 2-point minimum detectable lift at 80% power and α = 0.05 needs roughly 6,500 users per arm. Readout: the difference in the primary metric with a confidence interval, the guardrails checked against pre-agreed thresholds, and a novelty check comparing week 1 with weeks 3–4.
