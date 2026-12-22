"""Whitelisted DataFrame operations.

The LLM never writes pandas code. It sends a JSON spec, `validate_query_spec`
checks every field against fixed enums/types, and `run_query` executes a fixed
chain of steps (filter -> group -> aggregate -> sort -> top-n) on a single
user's rows. No eval, no exec, no string-built pandas expressions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .data import UserData
from .periods import Period, PeriodError, resolve_period

METRICS = ("spend", "income", "net", "count")
GROUP_BYS = ("parent_category", "subcategory", "merchant", "month")
SORTS = ("desc", "asc")
MAX_TOP_N = 20
PARENT_RE = re.compile(r"^[A-Z]{2,20}$")

CATEGORY_SYNONYMS = {
    "FOOD": ["food", "eat", "eating", "restaurant", "restaurants", "dining", "groceries", "grocery",
             "coffee", "fast food", "fastfood", "takeout", "lunch", "dinner"],
    "TRAVEL": ["travel", "trip", "trips", "flight", "flights", "hotel", "hotels", "vacation", "holiday"],
    "HOUSING": ["housing", "rent", "utilities", "utility", "internet", "home"],
    "TRANSPORT": ["transport", "transportation", "commute", "fuel", "gas", "rideshare", "uber", "lyft", "taxi"],
    "ENTERTAINMENT": ["entertainment", "streaming", "movies", "movie", "cinema"],
    "HEALTH": ["health", "gym", "fitness", "doctor", "pharmacy", "medical"],
    "FINANCE": ["insurance", "finance", "subscriptions", "subscription"],
    "SHOPPING": ["shopping", "clothes", "clothing", "electronics"],
    "EDUCATION": ["education", "course", "courses", "learning"],
    "PETS": ["pet", "pets", "dog", "cat"],
    "INCOME": ["income", "salary", "paycheck", "refund", "refunds", "cashback", "freelance"],
}


class OperationError(ValueError):
    pass


def detect_category(text: str, known: list[str]) -> Optional[str]:
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    for parent in known:
        if f" {parent.lower()} " in t:
            return parent
    for parent, words in CATEGORY_SYNONYMS.items():
        if parent in known and any(f" {w} " in t for w in words):
            return parent
    return None


@dataclass(frozen=True)
class QuerySpec:
    metric: str = "spend"
    period: str = "last_3_months"
    group_by: Optional[str] = None
    category_filter: Optional[str] = None
    sort: str = "desc"
    top_n: int = 10


def validate_query_spec(raw: dict, known_categories: list[str]) -> QuerySpec:
    if not isinstance(raw, dict):
        raise OperationError("spec must be an object")
    allowed = {"metric", "period", "group_by", "category_filter", "sort", "top_n", "user_id"}
    unknown = set(raw) - allowed
    if unknown:
        raise OperationError(f"unknown fields: {sorted(unknown)}")
    metric = raw.get("metric", "spend")
    if metric not in METRICS:
        raise OperationError(f"metric must be one of {METRICS}")
    group_by = raw.get("group_by")
    if group_by in ("", "none", "null"):
        group_by = None
    if group_by is not None and group_by not in GROUP_BYS:
        raise OperationError(f"group_by must be one of {GROUP_BYS} or null")
    sort = raw.get("sort", "desc")
    if sort not in SORTS:
        raise OperationError("sort must be 'asc' or 'desc'")
    top_n = raw.get("top_n", 10)
    if isinstance(top_n, bool) or not isinstance(top_n, (int, float)):
        raise OperationError("top_n must be an integer")
    top_n = max(1, min(int(top_n), MAX_TOP_N))
    cat = raw.get("category_filter")
    if cat in ("", None, "ALL", "all"):
        cat = None
    if cat is not None:
        cat = str(cat).strip().upper()
        if not PARENT_RE.match(cat) or cat not in known_categories:
            raise OperationError(f"category_filter must be one of {known_categories}")
    period = str(raw.get("period", "last_3_months"))
    return QuerySpec(metric=metric, period=period, group_by=group_by, category_filter=cat, sort=sort, top_n=top_n)


# ---------------------------------------------------------------- primitives
def filter_period(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    d = df["transaction_date"]
    return df[(d >= period.start) & (d <= period.end)]


def filter_category(df: pd.DataFrame, parent: Optional[str]) -> pd.DataFrame:
    return df if parent is None else df[df["parent_category"] == parent]


def apply_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "spend":
        return df[df["transaction_amount"] > 0].assign(value=lambda x: x["transaction_amount"])
    if metric == "income":
        return df[df["transaction_amount"] < 0].assign(value=lambda x: -x["transaction_amount"])
    if metric == "net":  # income minus spending: positive = saved
        return df.assign(value=lambda x: -x["transaction_amount"])
    return df.assign(value=1)  # count


_GROUP_COL = {"parent_category": "parent_category", "subcategory": "subcategory",
              "merchant": "merchant_name", "month": "month"}


def available_months(user: UserData, parent: Optional[str] = None) -> list[str]:
    df = filter_category(user.df, parent)
    return sorted(df["month"].unique().tolist())


def empty_suggestion(user: UserData, period: Period, parent: Optional[str]) -> str:
    months = available_months(user, parent)
    first = pd.Period(user.data_start, freq="M").strftime("%B %Y")
    last = pd.Period(user.today, freq="M").strftime("%B %Y")
    what = f"{parent.title()} transactions" if parent else "transactions"
    reason = (f"Your transaction history only covers {first} to {last}"
              if period.end < user.data_start or period.start > user.today
              else f"There are no {what} in {period.human}")
    if not months:
        return f"{reason}, and there are no {what} in your history at all."
    pretty = [pd.Period(m, freq="M").strftime("%b %Y") for m in months]
    shown = ", ".join(pretty[-6:])
    which = "that month" if len(pretty) == 1 else "one of those months"
    return f"{reason}. You do have {what} in {shown}; try asking about {which}."


def run_query(user: UserData, spec: QuerySpec) -> dict:
    try:
        period = resolve_period(spec.period, user.today, user.data_start)
    except PeriodError as exc:
        raise OperationError(str(exc)) from exc
    df = filter_category(filter_period(user.df, period), spec.category_filter)
    df = apply_metric(df, spec.metric)
    result = {
        "operation": "query_transactions",
        "spec": spec.__dict__,
        "period": period.as_dict(),
        "transaction_count": int(len(df)),
        "empty": bool(df.empty),
    }
    if df.empty:
        result["message"] = empty_suggestion(user, period, spec.category_filter)
        result["total"] = 0
        return result
    agg = "sum" if spec.metric != "count" else "count"
    result["total"] = int(df["value"].sum()) if agg == "sum" else int(len(df))
    if spec.group_by:
        grouped = df.groupby(_GROUP_COL[spec.group_by])["value"].agg(agg)
        grouped = grouped.sort_values(ascending=(spec.sort == "asc"))
        if spec.group_by == "month":
            grouped = grouped.sort_index()
        grouped = grouped.head(spec.top_n)
        result["rows"] = [{"key": str(k), "value": int(v)} for k, v in grouped.items()]
    return result


# --------------------------------------------------------- summaries/profile
def period_summary(user: UserData, period: Period, parent: Optional[str] = None) -> dict:
    """Deterministic numbers for a window; also the grounding set for the output check."""
    df = filter_category(filter_period(user.df, period), parent)
    spend = df[df["transaction_amount"] > 0]
    income = df[df["transaction_amount"] < 0]
    total_spend = int(spend["transaction_amount"].sum())
    total_income = int(-income["transaction_amount"].sum())
    by_cat = spend.groupby("parent_category")["transaction_amount"].sum().sort_values(ascending=False)
    out = {
        "period": period.as_dict(),
        "category_filter": parent,
        "transaction_count": int(len(df)),
        "total_spent": total_spend,
        "total_income": total_income,
        "net_savings": total_income - total_spend,
        "top_categories": [
            {"category": c, "amount": int(v), "share_pct": round(100 * v / total_spend) if total_spend else 0}
            for c, v in by_cat.head(5).items()
        ],
    }
    if df.empty:
        out["empty"] = True
        out["message"] = empty_suggestion(user, period, parent)
    return out


def build_profile(user: UserData) -> dict:
    df = user.df
    spend = user.spend
    months = df["month"].nunique()
    monthly_spend = spend.groupby("month")["transaction_amount"].sum()
    monthly_income = -user.income.groupby("month")["transaction_amount"].sum()
    top = spend.groupby("parent_category")["transaction_amount"].sum().sort_values(ascending=False)
    return {
        "user_id": user.user_id,
        "user_name": user.user_name,
        "date_range": {"start": df["transaction_date"].min().strftime("%Y-%m-%d"),
                       "end": df["transaction_date"].max().strftime("%Y-%m-%d")},
        "transaction_count": int(len(df)),
        "months_covered": int(months),
        "avg_monthly_spend": int(round(monthly_spend.mean())) if len(monthly_spend) else 0,
        "avg_monthly_income": int(round(monthly_income.mean())) if len(monthly_income) else 0,
        "top_categories": [{"category": c, "total": int(v)} for c, v in top.head(5).items()],
        "categories_present": sorted(df["parent_category"].unique().tolist()),
    }


RECURRING_SUBCATEGORIES = ("RENT", "INSURANCE", "STREAMING", "GYM", "INTERNET", "UTILITIES", "SUBSCRIPTION")


def unusual_recurring_charges(user: UserData, period: Period, min_extra: int = 100) -> list[dict]:
    """Months where a normally once-a-month bill was charged more than usual.

    Rent is checked at subcategory level (one home, one rent - a second landlord
    in the same month is exactly what we want to catch). Other bills are checked
    per merchant, because holding two insurers or two streaming services is
    normal. "Usual" is the most common monthly count across the user's history.
    Deterministic, so the LLM can only quote it, never invent it.
    """
    df = user.spend[user.spend["subcategory"].isin(RECURRING_SUBCATEGORIES)].copy()
    if df.empty:
        return []
    df["bill"] = df["subcategory"].where(df["subcategory"] == "RENT", df["subcategory"] + "|" + df["merchant_name"])
    out = []
    for bill, rows in df.groupby("bill"):
        per_month = rows.groupby("month").size()
        usual = int(per_month.mode().min())
        typical_amount = int(rows.groupby("month")["transaction_amount"].min().median())
        for month, n in per_month.items():
            start = pd.Period(month, freq="M").start_time
            if n <= usual or not (period.start <= start <= period.end):
                continue
            paid = int(rows[rows["month"] == month]["transaction_amount"].sum())
            extra = paid - typical_amount * usual
            if extra >= min_extra:
                out.append({"subcategory": bill.split("|")[0], "month": month, "charges": int(n),
                            "usual_charges": usual, "paid": paid, "extra_vs_usual": extra})
    out.sort(key=lambda r: (r["subcategory"], r["month"]))
    return out
