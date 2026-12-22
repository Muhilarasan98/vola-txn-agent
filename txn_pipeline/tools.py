"""Tool schemas registered with the LLM, argument validation and dispatch.

`ToolExecutor` is bound to ONE user for ONE request. Whatever `user_id` the
model puts in a tool call, the executor only ever runs against the bound
user's `UserData`; a mismatching id is refused and flagged.
"""
from __future__ import annotations

import json
from typing import Any

from . import charts
from .data import UserData
from .operations import OperationError, run_query, validate_query_spec
from .periods import MONTH_RE, PERIOD_KEYS

PERIOD_DESC = ("Time window. One of last_month, last_3_months, last_6_months, all; "
               "or a month YYYY-MM; or a range YYYY-MM:YYYY-MM.")


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


def tool_schemas(categories: list[str]) -> list[dict]:
    uid = {"type": "string", "description": "Target user id (must be the current user)"}
    cat_enum = [c for c in categories]
    return [
        _fn("plot_monthly_spending_trend",
            "Line chart of monthly spending totals with a 3-month rolling average. "
            "Use for 'how has my spending changed', trends, over time.",
            {"user_id": uid,
             "months": {"type": "integer", "minimum": 2, "maximum": 12, "default": 6},
             "category_filter": {"type": "string", "enum": cat_enum,
                                 "description": "Optional parent category, e.g. FOOD. Omit for all."}},
            ["user_id"]),
        _fn("plot_category_breakdown",
            "Donut chart of spending by parent category with total in the centre. "
            "Use for 'where is my money going', 'what did I spend most on'.",
            {"user_id": uid,
             "period": {"type": "string", "default": "last_3_months", "description": PERIOD_DESC},
             "top_n": {"type": "integer", "minimum": 2, "maximum": 10, "default": 7}},
            ["user_id"]),
        _fn("plot_income_vs_expense",
            "Grouped monthly bars (income green, expense red) with a net savings line. "
            "Use for 'am I saving', 'income vs spending', financial health.",
            {"user_id": uid,
             "months": {"type": "integer", "minimum": 2, "maximum": 12, "default": 6},
             "show_net_line": {"type": "boolean", "default": True}},
            ["user_id"]),
        _fn("plot_top_subcategories",
            "Horizontal bars of subcategories (or merchants) inside ONE parent category. "
            "Use for 'show me my food spending', 'what exactly do I spend on in X'.",
            {"user_id": uid,
             "parent_category": {"type": "string", "enum": cat_enum},
             "period": {"type": "string", "default": "last_3_months", "description": PERIOD_DESC},
             "top_n": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
             "breakdown": {"type": "string", "enum": ["subcategory", "merchant"], "default": "subcategory"}},
            ["user_id", "parent_category"]),
        _fn("query_transactions",
            "Exact numbers without a chart: filter -> group -> aggregate -> sort -> top-n over the "
            "user's own transactions. metric spend = money out, income = money in, net = income - spend.",
            {"user_id": uid,
             "metric": {"type": "string", "enum": ["spend", "income", "net", "count"], "default": "spend"},
             "period": {"type": "string", "default": "last_3_months", "description": PERIOD_DESC},
             "group_by": {"type": "string", "enum": ["parent_category", "subcategory", "merchant", "month"],
                          "description": "Omit for a single total"},
             "category_filter": {"type": "string", "enum": cat_enum, "description": "Omit for all"},
             "sort": {"type": "string", "enum": ["desc", "asc"], "default": "desc"},
             "top_n": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10}},
            ["user_id"]),
    ]


CHART_TOOLS = {"plot_monthly_spending_trend", "plot_category_breakdown",
               "plot_income_vs_expense", "plot_top_subcategories"}
ALL_TOOLS = CHART_TOOLS | {"query_transactions"}


class ToolArgumentError(ValueError):
    pass


def _int(args: dict, key: str, default: int, lo: int, hi: int) -> int:
    v = args.get(key, default)
    if v is None:
        v = default
    if isinstance(v, bool):
        raise ToolArgumentError(f"{key} must be an integer")
    try:
        v = int(v)
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{key} must be an integer") from exc
    return max(lo, min(v, hi))


def _period(args: dict, default: str) -> str:
    v = args.get("period") or default
    v = str(v).strip()
    if v in PERIOD_KEYS or MONTH_RE.match(v) or (":" in v and all(MONTH_RE.match(x) for x in v.split(":", 1))):
        return v
    raise ToolArgumentError(f"period must be one of {PERIOD_KEYS}, YYYY-MM or YYYY-MM:YYYY-MM")


def _category(args: dict, key: str, categories: list[str], required: bool) -> str | None:
    v = args.get(key)
    if v in (None, "", "null", "ALL", "all"):
        if required:
            raise ToolArgumentError(f"{key} is required")
        return None
    v = str(v).strip().upper()
    if v not in categories:
        raise ToolArgumentError(f"{key} must be one of {categories}")
    return v


class ToolExecutor:
    def __init__(self, user: UserData, output_dir: str, categories: list[str]):
        self.user = user
        self.output_dir = output_dir
        self.categories = categories
        self.calls: list[dict] = []     # what ran, for history/viz_state/audit
        self.flags: list[str] = []

    def validate(self, name: str, args: Any) -> dict:
        if name not in ALL_TOOLS:
            raise ToolArgumentError(f"unknown tool '{name}'")
        if not isinstance(args, dict):
            raise ToolArgumentError("arguments must be a JSON object")
        requested = args.get("user_id", self.user.user_id)
        if requested != self.user.user_id:
            # The model tried to reach another user. Refuse, never execute.
            self.flags.append("tool_cross_user_blocked")
            raise ToolArgumentError("you can only access the current user's data")
        if name == "plot_monthly_spending_trend":
            return {"months": _int(args, "months", 6, 2, 12),
                    "category_filter": _category(args, "category_filter", self.categories, False)}
        if name == "plot_category_breakdown":
            return {"period": _period(args, "last_3_months"), "top_n": _int(args, "top_n", 7, 2, 10)}
        if name == "plot_income_vs_expense":
            snl = args.get("show_net_line", True)
            return {"months": _int(args, "months", 6, 2, 12), "show_net_line": bool(snl) if snl is not None else True}
        if name == "plot_top_subcategories":
            bd = args.get("breakdown", "subcategory") or "subcategory"
            if bd not in ("subcategory", "merchant"):
                raise ToolArgumentError("breakdown must be subcategory or merchant")
            return {"parent_category": _category(args, "parent_category", self.categories, True),
                    "period": _period(args, "last_3_months"), "top_n": _int(args, "top_n", 5, 1, 10),
                    "breakdown": bd}
        spec = dict(args)
        spec.pop("user_id", None)
        if "period" in spec:
            spec["period"] = _period(spec, "last_3_months")
        try:
            return validate_query_spec(spec, self.categories).__dict__
        except OperationError as exc:
            raise ToolArgumentError(str(exc)) from exc

    def execute(self, name: str, raw_args: Any) -> dict:
        """Never raises: errors come back as a tool result the model can read."""
        try:
            args = self.validate(name, raw_args)
        except ToolArgumentError as exc:
            return {"tool": name, "ok": False, "error": str(exc)}
        try:
            if name == "query_transactions":
                spec = validate_query_spec(args, self.categories)
                result = run_query(self.user, spec)
            else:
                fn = getattr(charts, name)
                result = fn(self.user, self.output_dir, **args)
        except Exception as exc:  # defensive: a tool bug must not crash the request
            return {"tool": name, "ok": False, "error": f"tool failed: {type(exc).__name__}"}
        self.calls.append({"tool": name, "args": args, "empty": bool(result.get("empty"))})
        return {"tool": name, "ok": True, "args": args, **result}

    @staticmethod
    def to_message_content(result: dict) -> str:
        """What the LLM sees: the summary without the local file path."""
        slim = {k: v for k, v in result.items() if k != "path"}
        if "path" in result:
            slim["chart_created"] = True
        return json.dumps(slim, default=str)
