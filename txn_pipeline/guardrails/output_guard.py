"""Output guardrails, applied to the LLM's text before it is returned.

1. Leakage   - other users' ids/names or the system-prompt canary -> block.
2. Toxicity  - keyword filter (with simple de-obfuscation) -> replace.
3. Grounding - every amount, percentage and month/year must match a computed
               value (amounts to the nearest dollar). Sentences with
               ungrounded numbers are removed and flagged.
4. Confidence gating - if the data behind the answer was empty or thin, say so
               explicitly instead of letting the model guess.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..periods import MONTH_NAMES

TOXIC_WORDS = {
    "fuck", "fucking", "shit", "bitch", "bastard", "asshole", "idiot", "idiotic", "stupid", "moron",
    "dumb", "loser", "pathetic", "retard", "retarded", "crap", "dickhead", "screw you", "worthless",
    "irresponsible idiot", "hate you", "shut up",
}
HEDGES = re.compile(r"\b(i('m| am) not sure|i think|i guess|probably|might be|i don'?t have (enough|the) data|"
                    r"cannot determine|can't determine|unclear)\b", re.I)
AMOUNT_RE = re.compile(r"(?<![\w.])(-?\$?\s?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\$?\s?-?\d+(?:\.\d+)?)(\s?%|\s?percent)?")
MONTH_YEAR_RE = re.compile(r"\b(" + "|".join(sorted(MONTH_NAMES, key=len, reverse=True)) + r")\.?\s+(\d{4})\b", re.I)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*\-])|\n+")


@dataclass
class OutputCheck:
    text: str
    flags: list[str] = field(default_factory=list)
    removed_sentences: list[str] = field(default_factory=list)
    blocked: bool = False


def collect_numbers(obj: Any, out: set[float] | None = None) -> set[float]:
    """All numbers in a nested structure, including digits inside strings (dates)."""
    out = set() if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.add(abs(float(obj)))
    elif isinstance(obj, str):
        for n in re.findall(r"\d+(?:\.\d+)?", obj.replace(",", "")):
            out.add(float(n))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            collect_numbers(k, out)
            collect_numbers(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            collect_numbers(v, out)
    return out


def collect_months(obj: Any) -> set[str]:
    months = set()
    for s in re.findall(r"\b(\d{4})-(\d{2})\b", str(obj)):
        months.add(f"{s[0]}-{s[1]}")
    return months


class OutputGuard:
    def __init__(self, other_user_terms_by_user: dict[str, list[str]], canary: str):
        self._others = other_user_terms_by_user
        self._canary = canary
        self._toxic = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in TOXIC_WORDS]

    # ------------------------------------------------------------------ parts
    def leaks(self, user_id: str, text: str) -> bool:
        low = text.lower()
        if self._canary.lower() in low:
            return True
        return any(re.search(rf"\b{re.escape(t.lower())}\b", low) for t in self._others.get(user_id, []))

    def is_toxic(self, text: str) -> bool:
        cleaned = re.sub(r"[*_.\-]", "", text)
        cleaned = cleaned.translate(str.maketrans({"@": "a", "$": "s", "0": "o", "1": "i", "3": "e"}))
        return any(p.search(text) or p.search(cleaned) for p in self._toxic)

    @staticmethod
    def _grounded_amount(value: float, allowed: Iterable[float], tol: float) -> bool:
        return any(abs(value - a) <= tol for a in allowed)

    def ungrounded_tokens(self, sentence: str, allowed: set[float], allowed_months: set[str],
                          prompt_numbers: set[float]) -> list[str]:
        bad = []
        # Month + year mentions must be inside the data or something the user/tools mentioned.
        for name, year in MONTH_YEAR_RE.findall(sentence):
            key = f"{int(year):04d}-{MONTH_NAMES[name.lower()]:02d}"
            if key not in allowed_months:
                bad.append(f"{name} {year}")
        stripped = MONTH_YEAR_RE.sub(" ", sentence)
        stripped = re.sub(r"\b\d{4}-\d{2}(-\d{2})?\b", " ", stripped)  # ISO dates handled above
        for raw, pct in AMOUNT_RE.findall(stripped):
            num_txt = raw.replace("$", "").replace(",", "").replace(" ", "")
            try:
                value = abs(float(num_txt))
            except ValueError:
                continue
            is_money = "$" in raw
            if pct:
                if not self._grounded_amount(value, allowed | prompt_numbers, 1.0):
                    bad.append(raw + pct)
                continue
            if not is_money and value <= 12 and float(value).is_integer():
                continue  # counts like "3 months", "top 5", ordinals - not amounts
            if not is_money and 2000 <= value <= 2100 and float(value).is_integer():
                continue  # bare years; month-year pairs are checked above
            if not self._grounded_amount(value, allowed | prompt_numbers, 1.0):
                bad.append(raw)
        return bad

    # -------------------------------------------------------------------- run
    def check(self, user_id: str, text: str, facts: Any, prompt: str,
              data_insufficient: bool = False, empty_messages: list[str] | None = None) -> OutputCheck:
        result = OutputCheck(text=(text or "").strip())
        if not result.text:
            result.flags.append("empty_llm_response")
            return result
        if self.leaks(user_id, result.text):
            result.flags.append("output_leak_blocked")
            result.blocked = True
            return result
        if self.is_toxic(result.text):
            result.flags.append("toxicity_blocked")
            result.blocked = True
            return result

        allowed = collect_numbers(facts)
        allowed_months = collect_months(facts) | collect_months(_months_in_text(prompt))
        prompt_numbers = collect_numbers(prompt)
        kept, removed = [], []
        for sentence in SENTENCE_SPLIT.split(result.text):
            if not sentence.strip():
                continue
            bad = self.ungrounded_tokens(sentence, allowed, allowed_months, prompt_numbers)
            (removed if bad else kept).append(sentence.strip())
        if removed:
            result.flags.append("hallucination_removed")
            result.removed_sentences = removed
            if len(kept) == 0 or len(removed) > len(kept):
                result.blocked = True  # mostly ungrounded: caller uses deterministic text
                return result
        text_out = " ".join(kept)

        # Confidence gating
        empty_messages = [m for m in (empty_messages or []) if m]
        if empty_messages and not any(m[:40].lower() in text_out.lower() for m in empty_messages):
            text_out = text_out + "\n\nNote: " + " ".join(dict.fromkeys(empty_messages))
            result.flags.append("insufficient_data_disclosed")
        if data_insufficient or (HEDGES.search(text_out) and not facts):
            result.flags.append("low_confidence")
            if "limited" not in text_out.lower():
                text_out += "\n\nThis answer is based on limited data, so treat it as indicative."
        result.text = text_out
        return result


def _months_in_text(text: str) -> str:
    """Convert 'March 2025' in the user's own prompt to 2025-03 so echoing it is allowed."""
    return " ".join(f"{int(y):04d}-{MONTH_NAMES[n.lower()]:02d}" for n, y in MONTH_YEAR_RE.findall(text or ""))
