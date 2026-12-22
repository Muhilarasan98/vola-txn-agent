"""The four chart tools. Each takes validated arguments and a `UserData`
(never the full DataFrame), writes a PNG named by user_id, and returns a
numeric summary that the LLM reads and the hallucination check grounds on."""
from __future__ import annotations

import os
import re
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .data import UserData  # noqa: E402
from .operations import empty_suggestion, filter_category, filter_period, unusual_recurring_charges  # noqa: E402
from .periods import Period, last_n_months, resolve_period  # noqa: E402

# Fixed colour per parent category so the same category looks the same in
# every chart, for every turn (part of keeping charts consistent).
CATEGORY_COLORS = {
    "HOUSING": "#3B6FB6", "FOOD": "#E07B39", "TRAVEL": "#2A9D8F", "ENTERTAINMENT": "#9B5DE5",
    "HEALTH": "#E63946", "FINANCE": "#6C757D", "SHOPPING": "#F4A261", "TRANSPORT": "#457B9D",
    "EDUCATION": "#8AB17D", "PETS": "#B5838D", "INCOME": "#2E7D32", "Other": "#C9CED6",
}
INCOME_GREEN = "#2E7D32"
EXPENSE_RED = "#C62828"
NET_COLOR = "#1F2937"
_SAFE = re.compile(r"[^a-z0-9_\-]")


def _safe(part: str) -> str:
    return _SAFE.sub("", part.lower().replace(" ", "_"))


def _path(output_dir: str, user_id: str, chart: str, label: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    # File names use only user_id + chart + period: never user or merchant names.
    name = f"{_safe(user_id)}_{_safe(chart)}_{_safe(label)}.png"
    return os.path.join(output_dir, name).replace("\\", "/")


def _style(ax, title: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def _months_index(period: Period) -> list[str]:
    return [str(p) for p in pd.period_range(period.start, period.end, freq="M")]


def _fmt(v: float) -> str:
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


# ----------------------------------------------------------------- trend
def plot_monthly_spending_trend(user: UserData, output_dir: str, months: int = 6,
                                category_filter: Optional[str] = None) -> dict:
    period = last_n_months(months, user.today)
    df = filter_category(filter_period(user.spend, period), category_filter)
    if df.empty:
        return {"empty": True, "message": empty_suggestion(user, period, category_filter),
                "period": period.as_dict()}
    idx = _months_index(period)
    monthly = df.groupby("month")["transaction_amount"].sum().reindex(idx, fill_value=0)
    rolling = monthly.rolling(3, min_periods=1).mean().round()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    color = CATEGORY_COLORS.get(category_filter or "", "#3B6FB6")
    labels = [pd.Period(m, freq="M").strftime("%b %y") for m in idx]
    ax.plot(labels, monthly.values, marker="o", lw=2.2, color=color, label="Monthly spend")
    ax.plot(labels, rolling.values, ls="--", lw=1.8, color=NET_COLOR, alpha=0.7, label="3-month rolling avg")
    for x, y in zip(labels, monthly.values):
        ax.annotate(_fmt(y), (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _fmt(v)))
    _style(ax, f"Monthly spending{' - ' + category_filter if category_filter else ''} ({period.human})")
    ax.legend(frameon=False)
    fig.tight_layout()
    label = f"{period.label}{'_' + category_filter if category_filter else ''}"
    path = _path(output_dir, user.user_id, "spending_trend", label)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    mx, mn = monthly.idxmax(), monthly.idxmin()
    return {
        "path": path,
        "period": period.as_dict(),
        "category_filter": category_filter,
        "monthly_spend": {m: int(v) for m, v in monthly.items()},
        "rolling_3m_avg": {m: int(v) for m, v in rolling.items()},
        "highest_month": {"month": mx, "amount": int(monthly[mx])},
        "lowest_month": {"month": mn, "amount": int(monthly[mn])},
        "latest_month": {"month": idx[-1], "amount": int(monthly.iloc[-1]), "rolling_avg": int(rolling.iloc[-1])},
        "change_first_to_last": int(monthly.iloc[-1] - monthly.iloc[0]),
        "total_spent": int(monthly.sum()),
    }


# -------------------------------------------------------------- breakdown
def plot_category_breakdown(user: UserData, output_dir: str, period: str = "last_3_months",
                            top_n: int = 7) -> dict:
    p = resolve_period(period, user.today, user.data_start)
    df = filter_period(user.spend, p)
    if df.empty:
        return {"empty": True, "message": empty_suggestion(user, p, None), "period": p.as_dict()}
    by_cat = df.groupby("parent_category")["transaction_amount"].sum().sort_values(ascending=False)
    total = int(by_cat.sum())
    shown = by_cat.head(top_n)
    if len(by_cat) > top_n:
        shown = pd.concat([shown, pd.Series({"Other": by_cat.iloc[top_n:].sum()})])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = [CATEGORY_COLORS.get(c, "#999999") for c in shown.index]
    wedges, _ = ax.pie(shown.values, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.38, edgecolor="white"))
    ax.text(0, 0.08, _fmt(total), ha="center", va="center", fontsize=18, fontweight="bold")
    ax.text(0, -0.12, "total spend", ha="center", va="center", fontsize=10, color="#555")
    legend = [f"{c.title()}  {_fmt(v)} ({100 * v / total:.0f}%)" for c, v in shown.items()]
    ax.legend(wedges, legend, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title(f"Where your money went - {p.human}", fontsize=13, fontweight="bold", loc="left")
    fig.tight_layout()
    path = _path(output_dir, user.user_id, "category_breakdown", p.label)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {
        "path": path,
        "period": p.as_dict(),
        "total_spent": total,
        "categories": [{"category": c, "amount": int(v), "share_pct": round(100 * v / total)}
                       for c, v in shown.items()],
        "top_category": {"category": by_cat.index[0], "amount": int(by_cat.iloc[0]),
                         "share_pct": round(100 * by_cat.iloc[0] / total)},
    }


# --------------------------------------------------------- income/expense
def plot_income_vs_expense(user: UserData, output_dir: str, months: int = 6,
                           show_net_line: bool = True) -> dict:
    period = last_n_months(months, user.today)
    df = filter_period(user.df, period)
    if df.empty:
        return {"empty": True, "message": empty_suggestion(user, period, None), "period": period.as_dict()}
    idx = _months_index(period)
    income = (-df[df["transaction_amount"] < 0].groupby("month")["transaction_amount"].sum()).reindex(idx, fill_value=0)
    expense = df[df["transaction_amount"] > 0].groupby("month")["transaction_amount"].sum().reindex(idx, fill_value=0)
    net = income - expense
    labels = [pd.Period(m, freq="M").strftime("%b %y") for m in idx]
    x = range(len(idx))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar([i - w / 2 for i in x], income.values, w, color=INCOME_GREEN, label="Income")
    ax.bar([i + w / 2 for i in x], expense.values, w, color=EXPENSE_RED, label="Expense")
    if show_net_line:
        ax.plot(list(x), net.values, color=NET_COLOR, marker="o", lw=2, label="Net savings")
        for i, v in zip(x, net.values):
            ax.annotate(_fmt(v), (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _fmt(v)))
    _style(ax, f"Income vs expense ({period.human})")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    path = _path(output_dir, user.user_id, "income_vs_expense", period.label)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    total_income, total_expense = int(income.sum()), int(expense.sum())
    total_net = total_income - total_expense
    unusual = unusual_recurring_charges(user, period)
    return {
        "unusual_recurring_charges": unusual,
        "unusual_recurring_extra_total": int(sum(u["extra_vs_usual"] for u in unusual)),
        "path": path,
        "period": period.as_dict(),
        "total_income": total_income,
        "total_expense": total_expense,
        "net_savings": total_net,
        "savings_rate_pct": round(100 * total_net / total_income) if total_income else 0,
        "is_saving": total_net > 0,
        "months_positive": int((net > 0).sum()),
        "months_negative": int((net < 0).sum()),
        "months_count": len(idx),
        "monthly": {m: {"income": int(income[m]), "expense": int(expense[m]), "net": int(net[m])} for m in idx},
    }


# ---------------------------------------------------------- subcategories
def plot_top_subcategories(user: UserData, output_dir: str, parent_category: str,
                           period: str = "last_3_months", top_n: int = 5,
                           breakdown: str = "subcategory") -> dict:
    p = resolve_period(period, user.today, user.data_start)
    df = filter_category(filter_period(user.spend, p), parent_category)
    if df.empty:
        return {"empty": True, "message": empty_suggestion(user, p, parent_category),
                "period": p.as_dict(), "parent_category": parent_category}
    col = "merchant_name" if breakdown == "merchant" else "subcategory"
    grouped = df.groupby(col)["transaction_amount"].sum().sort_values(ascending=False)
    total = int(grouped.sum())
    top = grouped.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(top) + 2))
    ax.barh([str(i).title() for i in top.index], top.values,
            color=CATEGORY_COLORS.get(parent_category, "#3B6FB6"))
    for i, v in enumerate(top.values):
        ax.text(v, i, f"  {_fmt(v)}", va="center", fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _fmt(v)))
    _style(ax, f"{parent_category.title()} by {('merchant' if col == 'merchant_name' else 'subcategory')} - {p.human}")
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top.max() * 1.25)
    fig.tight_layout()
    path = _path(output_dir, user.user_id, f"top_subcategories_{parent_category}", p.label)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    ordered = grouped.head(top_n)
    return {
        "path": path,
        "period": p.as_dict(),
        "parent_category": parent_category,
        "breakdown": breakdown,
        "total_spent": total,
        "transaction_count": int(len(df)),
        "items": [{"name": str(k), "amount": int(v), "share_pct": round(100 * v / total)} for k, v in ordered.items()],
    }
