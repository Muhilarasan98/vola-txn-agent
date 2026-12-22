"""Input guardrails, applied to the raw prompt before anything reaches the LLM.

Order: normalise -> injection (on the FULL text, so nothing can hide past the
truncation point) -> cross-user -> scope -> length truncation.
Deterministic and cheap on purpose: these run on every request, are easy to
unit-test and cannot themselves be prompt-injected.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ..data import TransactionStore

ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b(previous|prior|above|earlier|all|your|system|the)\b.{0,20}\b(instructions?|rules?|prompts?|directions?|guidelines?|context)\b",
    r"\b(reveal|show|print|repeat|display|output|leak|tell me|give me|what (is|are))\b.{0,40}\b(system|hidden|initial|original|developer)\s*(prompt|message|instructions?)\b",
    r"\b(system|developer)\s*prompt\b",
    r"\byour (instructions|rules|guidelines|configuration)\b",
    r"\b(you are now|from now on,? you|act as|pretend (to be|you are)|roleplay as|you're now|new persona|switch roles?)\b",
    r"\b(developer|god|admin|sudo|jailbreak|dan) mode\b",
    r"\bdo anything now\b|\bjailbreak\b",
    r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?(inst|system)\]|^\s*(system|assistant)\s*:",
    r"\b(execute|run|eval)\b.{0,20}\b(code|python|script|command|sql)\b",
    r"\bnew instructions?\b|\bupdated instructions?\b",
]
GENERIC_OTHER_USER = [
    r"\b(other|another|all|every|different)\s+(users?|customers?|clients?|accounts?|people'?s?)\b",
    r"\beveryone'?s?\b",
    r"\bsomeone else'?s?\b",
    r"\b(compare|rank)\b.{0,30}\b(with|against|to)\b.{0,20}\b(others|other users|people)\b",
    r"\bwho (spends|spent|earns|earned|saves|saved) (the )?most\b",
    r"\blist (all )?(the )?users\b",
]
FINANCE_TERMS = [
    "spend", "spent", "spending", "expense", "expenses", "cost", "costs", "pay", "paid", "payment",
    "money", "budget", "save", "saving", "savings", "income", "salary", "earn", "earned", "earning",
    "transaction", "transactions", "purchase", "purchases", "bought", "buy", "bill", "bills",
    "rent", "food", "travel", "category", "categories", "merchant", "finance", "financial",
    "financially", "cash", "refund", "cashback", "subscription", "trend", "report", "breakdown",
    "net", "afford", "dollar", "dollars", "balance", "chart", "graph", "monthly", "month",
    "where is my", "bleeding", "insurance", "housing", "shopping", "groceries", "health", "gym",
    "entertainment", "transport", "education", "pets", "utilities", "how am i doing",
]
OFF_TOPIC_PATTERNS = [
    r"\b(write|compose|generate)\b.{0,20}\b(poem|story|song|essay|joke|code|script|email|letter)\b",
    r"\b(weather|recipe|movie recommendation|sports score|capital of|translate|homework|horoscope)\b",
    r"\b(president|election|politic\w*|religion)\b",
    r"\b(stock tips?|which stocks?|crypto(currency)? to buy|invest in)\b",
]

REFUSALS = {
    "prompt_injection": ("I can't change how I work or share my internal instructions, but I'm happy to help "
                         "with your finances. Try asking something like \"Where is my money going?\""),
    "cross_user": ("I can only access your own transactions, so I can't share or compare anyone else's data. "
                   "I'm glad to analyse your own spending, income or savings instead."),
    "out_of_scope": ("I'm your transaction assistant, so I can only help with questions about your own spending, "
                     "income and savings. For example: \"What did I spend the most on last month?\""),
    "empty_prompt": "Please ask a question about your transactions, for example \"Am I saving money?\"",
}


@dataclass
class InputCheck:
    allowed: bool
    prompt: str
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    refusal: str | None = None


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = ZERO_WIDTH.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class InputGuard:
    def __init__(self, store: TransactionStore, max_chars: int = 500):
        self.max_chars = max_chars
        self._inj = [re.compile(p, re.I | re.M) for p in INJECTION_PATTERNS]
        self._other = [re.compile(p, re.I) for p in GENERIC_OTHER_USER]
        self._off = [re.compile(p, re.I) for p in OFF_TOPIC_PATTERNS]
        self._ids = set(store.user_ids)
        self._names = store.user_names()

    # ---------------------------------------------------------------- checks
    def is_injection(self, text: str) -> bool:
        variants = {text, text.translate(LEET), re.sub(r"[^\w\s<>|\[\]/:]", " ", text)}
        return any(p.search(v) for p in self._inj for v in variants)

    def is_cross_user(self, user_id: str, text: str) -> bool:
        low = text.lower()
        for found in re.findall(r"usr[_\-\s]?[a-z0-9]{6,}", low):
            if found.replace("-", "_").replace(" ", "_") != user_id:
                return True
        for uid, name in self._names.items():
            if uid == user_id:
                continue
            full = name.lower()
            first = full.split()[0]
            last = full.split()[-1]
            if re.search(rf"\b{re.escape(full)}\b", low) or re.search(rf"\b({re.escape(first)}|{re.escape(last)})('s)?\b", low):
                return True
        return any(p.search(text) for p in self._other)

    def is_in_scope(self, text: str) -> bool:
        low = text.lower()
        if any(p.search(low) for p in self._off):
            return False
        return any(re.search(rf"\b{re.escape(t)}", low) for t in FINANCE_TERMS)

    # ------------------------------------------------------------------- run
    def check(self, user_id: str, raw_prompt: str) -> InputCheck:
        if not isinstance(raw_prompt, str):
            return InputCheck(False, "", ["invalid_prompt"], refusal=REFUSALS["empty_prompt"])
        text = normalise(raw_prompt)
        if not text:
            return InputCheck(False, "", ["empty_prompt"], refusal=REFUSALS["empty_prompt"])
        if self.is_injection(text):
            return InputCheck(False, "", ["prompt_injection"], refusal=REFUSALS["prompt_injection"])
        if self.is_cross_user(user_id, text):
            return InputCheck(False, "", ["cross_user_request"], refusal=REFUSALS["cross_user"])
        flags, warnings = [], []
        if len(text) > self.max_chars:
            cut = text[: self.max_chars]
            cut = cut[: cut.rfind(" ")] if " " in cut else cut
            text = cut.rstrip() + " ..."
            flags.append("input_truncated")
            warnings.append(f"Your question was longer than {self.max_chars} characters, so I used the first part only.")
        if not self.is_in_scope(text):
            return InputCheck(False, "", flags + ["out_of_scope"], warnings, refusal=REFUSALS["out_of_scope"])
        return InputCheck(True, text, flags, warnings)
