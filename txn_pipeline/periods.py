"""Relative and explicit time windows, anchored to the dataset's "today"."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import pandas as pd

PERIOD_KEYS = ("last_month", "last_3_months", "last_6_months", "all")
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
MONTH_NAMES = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
WORD_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


class PeriodError(ValueError):
    pass


@dataclass(frozen=True)
class Period:
    key: str
    start: pd.Timestamp
    end: pd.Timestamp  # inclusive
    label: str          # machine label used in file names, e.g. 2025-11

    @property
    def human(self) -> str:
        s, e = self.start, self.end
        if s.to_period("M") == e.to_period("M"):
            return s.strftime("%B %Y")
        return f"{s.strftime('%b %Y')} to {e.strftime('%b %Y')}"

    @property
    def phrase(self) -> str:
        """Prose form: 'in November 2025' / 'between October and December 2025'."""
        s, e = self.start, self.end
        if s.to_period("M") == e.to_period("M"):
            return f"in {s.strftime('%B %Y')}"
        if s.year == e.year:
            return f"between {s.strftime('%B')} and {e.strftime('%B %Y')}"
        return f"between {s.strftime('%B %Y')} and {e.strftime('%B %Y')}"

    def as_dict(self) -> dict:
        return {"key": self.key, "start": self.start.strftime("%Y-%m-%d"),
                "end": self.end.strftime("%Y-%m-%d"), "label": self.human, "phrase": self.phrase}


def _month_bounds(month: pd.Period) -> tuple[pd.Timestamp, pd.Timestamp]:
    return month.start_time.normalize(), month.end_time.normalize()


def last_n_months(n: int, today: pd.Timestamp) -> Period:
    """Last n calendar months including today's month (last 3 = Oct-Dec)."""
    end_m = today.to_period("M")
    start_m = end_m - (n - 1)
    start, _ = _month_bounds(start_m)
    _, end = _month_bounds(end_m)
    return Period(f"last_{n}_months", start, end, f"{start_m}_to_{end_m}")


def resolve_period(key: str, today: pd.Timestamp, data_start: pd.Timestamp) -> Period:
    key = (key or "").strip()
    if key == "last_month":
        m = today.to_period("M") - 1
        s, e = _month_bounds(m)
        return Period(key, s, e, str(m))
    if key == "last_3_months":
        p = last_n_months(3, today)
        return Period(key, p.start, p.end, p.label)
    if key == "last_6_months":
        p = last_n_months(6, today)
        return Period(key, p.start, p.end, p.label)
    if key == "all":
        s = data_start.to_period("M")
        e = today.to_period("M")
        return Period(key, _month_bounds(s)[0], _month_bounds(e)[1], "all")
    if MONTH_RE.match(key):
        m = pd.Period(key, freq="M")
        s, e = _month_bounds(m)
        return Period(key, s, e, key)
    if ":" in key:
        a, b = key.split(":", 1)
        if MONTH_RE.match(a) and MONTH_RE.match(b) and a <= b:
            s = _month_bounds(pd.Period(a, freq="M"))[0]
            e = _month_bounds(pd.Period(b, freq="M"))[1]
            return Period(key, s, e, f"{a}_to_{b}")
    raise PeriodError(f"unsupported period '{key}'")


def parse_period_from_text(text: str, today: pd.Timestamp) -> Optional[str]:
    """Best-effort extraction of a period key from a natural-language prompt.

    Returns None when the prompt names no period, so callers can pick defaults.
    """
    t = text.lower()
    m = re.search(r"\b(?:last|past|previous)\s+(\d{1,2}|" + "|".join(WORD_NUMBERS) + r")\s+months?\b", t)
    if m:
        raw = m.group(1)
        n = int(raw) if raw.isdigit() else WORD_NUMBERS[raw]
        if n <= 1:
            return "last_month"
        if n <= 3:
            return "last_3_months"
        if n <= 6:
            return "last_6_months"
        return "all"
    if re.search(r"\b(last|previous|past)\s+month\b", t):
        return "last_month"
    if re.search(r"\b(last|past)\s+quarter\b", t):
        return "last_3_months"
    if re.search(r"\b(half[- ]year|last six months)\b", t):
        return "last_6_months"
    if re.search(r"\b(all[- ]time|ever|overall|this year|so far|entire history)\b", t):
        return "all"
    if re.search(r"\bthis month\b", t):
        return today.strftime("%Y-%m")
    # Explicit "March 2025" / "Mar 2025" / "in march"
    names = "|".join(sorted(MONTH_NAMES, key=len, reverse=True))
    m = re.search(rf"\b({names})\.?\s*,?\s*(\d{{4}})\b", t)
    if m:
        return f"{int(m.group(2)):04d}-{MONTH_NAMES[m.group(1)]:02d}"
    m = re.search(rf"\b(?:in|during|for)\s+({names})\b", t)
    if m:
        month = MONTH_NAMES[m.group(1)]
        year = today.year if month <= today.month else today.year - 1
        return f"{year:04d}-{month:02d}"
    m = re.search(r"\b(\d{4})-(0[1-9]|1[0-2])\b", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return None
