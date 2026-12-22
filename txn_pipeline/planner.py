"""Deterministic planner + composer.

Used in two places:
  * MockLLM (MOCK_LLM=1): so tests and the offline demo exercise the real
    tool-calling loop without a network.
  * Graceful degradation: when the LLM is down, times out or the breaker is
    open, the pipeline still answers from raw DataFrame statistics.
"""
from __future__ import annotations

import re
from typing import Optional

import pandas as pd

from .operations import detect_category
from .periods import parse_period_from_text


def plan_tool_calls(prompt: str, user_id: str, today: pd.Timestamp, categories: list[str],
                    profile: Optional[dict] = None) -> list[tuple[str, dict]]:
    t = prompt.lower()
    period = parse_period_from_text(prompt, today)
    cat = detect_category(prompt, categories)
    if cat == "INCOME":
        cat = None
    base = {"user_id": user_id}

    if re.search(r"\b(full|complete|overall|entire)\b.{0,25}\b(report|picture|overview|summary|review)\b", t):
        top_cat = None
        if profile and profile.get("top_categories"):
            top_cat = profile["top_categories"][0]["category"]
        calls = [
            ("plot_income_vs_expense", {**base, "months": 6, "show_net_line": True}),
            ("plot_category_breakdown", {**base, "period": period or "last_3_months", "top_n": 7}),
            ("plot_monthly_spending_trend", {**base, "months": 6}),
        ]
        if top_cat:
            calls.append(("plot_top_subcategories", {**base, "parent_category": top_cat,
                                                     "period": period or "last_3_months", "top_n": 5}))
        return calls
    if re.search(r"how am i doing|financial health|doing financially|my finances", t):
        return [("plot_income_vs_expense", {**base, "months": 6, "show_net_line": True}),
                ("plot_category_breakdown", {**base, "period": period or "last_3_months", "top_n": 7})]
    if re.search(r"\b(sav(e|ing|ings)|income vs|vs\.? expense|bleeding|net\b|earn(ing|ed)? more|living within)", t):
        months = 6 if period in (None, "last_6_months") else (3 if period == "last_3_months" else 6)
        return [("plot_income_vs_expense", {**base, "months": months, "show_net_line": True})]
    if re.search(r"\b(trend|over time|changed|change|month over month|monthly|trajectory)\b", t):
        args = {**base, "months": 6}
        if cat:
            args["category_filter"] = cat
        return [("plot_monthly_spending_trend", args)]
    if cat:
        if period and re.match(r"^\d{4}-\d{2}", period):
            return [("query_transactions", {**base, "metric": "spend", "period": period,
                                            "category_filter": cat, "group_by": "subcategory"})]
        return [("plot_top_subcategories", {**base, "parent_category": cat,
                                             "period": period or "last_3_months", "top_n": 5})]
    if re.search(r"\bhow much\b", t) and period:
        return [("query_transactions", {**base, "metric": "spend", "period": period, "group_by": "parent_category"})]
    return [("plot_category_breakdown", {**base, "period": period or "last_3_months", "top_n": 7})]


def _usd(v: int | float) -> str:
    return f"${abs(v):,.0f}"


def _month(m: str) -> str:
    return pd.Period(m, freq="M").strftime("%B %Y")


def compose_answer(prompt: str, results: list[dict]) -> str:
    """Plain, grounded text built only from tool-result numbers."""
    parts: list[str] = []
    for r in results:
        if not r.get("ok"):
            continue
        if r.get("empty"):
            parts.append(r.get("message", "There is no data for that request."))
            continue
        tool = r["tool"]
        label = r["period"]["phrase"]
        if tool == "plot_category_breakdown":
            top = r["top_category"]
            cats = [c for c in r["categories"] if c["category"] != top["category"]][:2]
            s = (f"{label[0].upper() + label[1:]} you spent {_usd(r['total_spent'])} in total. Your biggest category was "
                 f"{top['category'].title()} at {_usd(top['amount'])} ({top['share_pct']}% of your spending)")
            if cats:
                s += ", followed by " + " and ".join(f"{c['category'].title()} ({_usd(c['amount'])})" for c in cats)
            parts.append(s + ".")
        elif tool == "plot_income_vs_expense":
            net = r["net_savings"]
            verdict = "Yes, you are saving money." if net > 0 else "No, right now you are spending more than you earn."
            s = (f"{verdict} {label[0].upper() + label[1:]} you brought in {_usd(r['total_income'])} and spent "
                 f"{_usd(r['total_expense'])}, ")
            s += (f"leaving {_usd(net)} saved ({r['savings_rate_pct']}% of income)." if net > 0
                  else f"a shortfall of {_usd(net)}.")
            s += f" {r['months_positive']} of {r['months_count']} months ended with money left over."
            unusual = r.get("unusual_recurring_charges") or []
            if unusual:
                big = max(unusual, key=lambda u: u["extra_vs_usual"])["subcategory"]
                months = [_month(u["month"]) for u in unusual if u["subcategory"] == big]
                when = months[0] if len(months) == 1 else ", ".join(months[:-1]) + " and " + months[-1]
                s += (f" Worth checking: you paid {big.lower()} more than once in {when}. Extra recurring "
                      f"charges like this came to {_usd(r['unusual_recurring_extra_total'])} in this period.")
            parts.append(s)
        elif tool == "plot_monthly_spending_trend":
            hi, lo, last = r["highest_month"], r["lowest_month"], r["latest_month"]
            scope = f"{r['category_filter'].title()} spending" if r.get("category_filter") else "Your spending"
            direction = "up" if r["change_first_to_last"] > 0 else "down"
            parts.append(
                f"{scope} {label} peaked in {_month(hi['month'])} at {_usd(hi['amount'])} and was lowest in "
                f"{_month(lo['month'])} at {_usd(lo['amount'])}. In {_month(last['month'])} you spent "
                f"{_usd(last['amount'])} against a 3-month rolling average of {_usd(last['rolling_avg'])}, "
                f"so the overall direction since the start of the window is {direction}.")
        elif tool == "plot_top_subcategories":
            items = r["items"]
            s = (f"{label[0].upper() + label[1:]} you spent {_usd(r['total_spent'])} on {r['parent_category'].title()} across "
                 f"{r['transaction_count']} transactions. The largest part was {items[0]['name'].title()} at "
                 f"{_usd(items[0]['amount'])} ({items[0]['share_pct']}%)")
            if len(items) > 1:
                s += ", then " + ", ".join(f"{i['name'].title()} ({_usd(i['amount'])})" for i in items[1:3])
            parts.append(s + ".")
        elif tool == "query_transactions":
            spec = r["spec"]
            what = {"spend": "spent", "income": "received", "net": "netted", "count": "made"}[spec["metric"]]
            scope = f" on {spec['category_filter'].title()}" if spec.get("category_filter") else ""
            unit = "" if spec["metric"] == "count" else "$"
            s = f"{label[0].upper() + label[1:]} you {what} {unit}{abs(r['total']):,}{scope}"
            if spec["metric"] == "count":
                s += " transactions"
            if r.get("rows"):
                s += ". Breakdown: " + ", ".join(f"{row['key'].title()} {unit}{row['value']:,}" for row in r["rows"][:5])
            parts.append(s + ".")
    if not parts:
        return "I couldn't find data to answer that. Try asking about a month between May and December 2025."
    return "\n\n".join(parts)
