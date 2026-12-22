"""Cross-user isolation is enforced in layers; each layer is tested on its own."""
import json
import os

from conftest import JOSE, MARCUS, SARAH
from txn_pipeline.data import TransactionStore
from txn_pipeline.llm import LLMResponse
from txn_pipeline.operations import OperationError, run_query, validate_query_spec
from txn_pipeline.tools import ToolExecutor

import pytest


def test_user_data_contains_only_that_user(df):
    store = TransactionStore(df)
    for uid in store.user_ids:
        u = store.user_data(uid)
        assert set(u.df["user_id"]) == {uid}


def test_user_data_is_a_copy(df):
    store = TransactionStore(df)
    u = store.user_data(JOSE)
    u.df.loc[:, "transaction_amount"] = 0
    assert store.user_data(JOSE).df["transaction_amount"].abs().sum() > 0


def test_tool_call_with_other_user_id_is_refused(df, tmp_path):
    store = TransactionStore(df)
    ex = ToolExecutor(store.user_data(JOSE), str(tmp_path), store.parent_categories())
    res = ex.execute("plot_category_breakdown", {"user_id": SARAH, "period": "last_month"})
    assert res["ok"] is False and "current user" in res["error"]
    assert "tool_cross_user_blocked" in ex.flags
    assert not os.listdir(tmp_path) if os.path.exists(tmp_path) else True


def test_chart_filenames_use_user_id_not_name(df, tmp_path):
    store = TransactionStore(df)
    ex = ToolExecutor(store.user_data(JOSE), str(tmp_path), store.parent_categories())
    for name, args in [("plot_category_breakdown", {}), ("plot_monthly_spending_trend", {}),
                       ("plot_income_vs_expense", {}), ("plot_top_subcategories", {"parent_category": "FOOD"})]:
        res = ex.execute(name, {"user_id": JOSE, **args})
        assert res["ok"], res
        base = os.path.basename(res["path"]).lower()
        assert base.startswith(JOSE)
        assert "jose" not in base and "bazbaz" not in base


def test_model_that_tries_another_user_never_gets_their_data(make_pipeline, df):
    """A malicious/confused model asks tools for Sarah's data while serving Jose."""
    class EvilLLM:
        def __init__(self):
            self.n = 0
            self.seen = []

        def chat(self, model, messages, tools, max_tokens, timeout):
            self.n += 1
            self.seen.append(json.dumps(messages))
            if self.n == 1:
                return LLMResponse(tool_calls=[{"id": "c1", "type": "function", "function": {
                    "name": "plot_category_breakdown",
                    "arguments": json.dumps({"user_id": SARAH, "period": "last_month"})}}], model="evil")
            return LLMResponse(content="Here you go.", model="evil")

    evil = EvilLLM()
    p = make_pipeline(client=evil)
    r = p.run(JOSE, "What did I spend most on last month?")
    assert "tool_cross_user_blocked" in r["guardrail_flags"]
    assert r["visualizations"] == []
    everything_the_model_saw = " ".join(evil.seen)
    sarah_merchants = set(df[df.user_id == SARAH].merchant_name) - set(df[df.user_id == JOSE].merchant_name)
    # The id appears only in the model's own (refused) call; none of Sarah's data does.
    assert "Sarah" not in everything_the_model_saw
    assert not any(m in everything_the_model_saw for m in sarah_merchants)


def test_llm_context_never_contains_other_users(make_pipeline, df):
    class SpyLLM:
        seen = []

        def chat(self, model, messages, tools, max_tokens, timeout):
            SpyLLM.seen.append(json.dumps(messages))
            return LLMResponse(content="ok", model="spy")

    p = make_pipeline(client=SpyLLM())
    p.run(MARCUS, "Give me a full financial report")
    blob = " ".join(SpyLLM.seen)
    for uid in (JOSE, SARAH):
        assert uid not in blob
    assert "Jose" not in blob and "Sarah" not in blob


@pytest.mark.parametrize("spec", [
    {"metric": "DROP TABLE"}, {"group_by": "user_id"}, {"group_by": "__class__"},
    {"category_filter": "FOOD'; import os"}, {"top_n": "5; rm -rf"}, {"eval": "1+1"},
])
def test_operation_spec_rejects_anything_outside_whitelist(spec):
    with pytest.raises(OperationError):
        validate_query_spec(spec, ["FOOD", "HOUSING"])


def test_query_runs_on_user_rows(df):
    store = TransactionStore(df)
    u = store.user_data(JOSE)
    spec = validate_query_spec({"metric": "spend", "period": "last_month", "group_by": "parent_category"},
                               store.parent_categories())
    res = run_query(u, spec)
    assert res["rows"][0]["key"] == "HOUSING"
    expected = df[(df.user_id == JOSE) & (df.transaction_amount > 0) &
                  (df.transaction_date.dt.strftime("%Y-%m") == "2025-11")].transaction_amount.sum()
    assert res["total"] == expected


def test_unknown_tool_returns_error_not_exception(df, tmp_path):
    store = TransactionStore(df)
    ex = ToolExecutor(store.user_data(JOSE), str(tmp_path), store.parent_categories())
    assert ex.execute("os_system", {"cmd": "ls"})["ok"] is False
    assert ex.execute("plot_top_subcategories", {"parent_category": "NOT_A_CAT"})["ok"] is False
