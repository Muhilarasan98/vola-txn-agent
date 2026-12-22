"""Data loading and the user-isolation boundary.

`TransactionStore` owns the full DataFrame. The only way any other component
gets transaction rows is `store.user_data(user_id)`, which returns a
`UserData` holding a *copy* of that one user's rows. Operations, chart tools
and the LLM context builder only ever accept `UserData`, never the store, so
reading another user's rows would need a code change, not a clever prompt.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = {
    "user_id": "Unique user identifier",
    "user_name": "Display name",
    "transaction_date": "Transaction date",
    "transaction_amount": "Signed whole-dollar amount. Negative = money in (salary, refunds, cashback); positive = money out (spending)",
    "transaction_category_detail": "SUBCATEGORY_PARENT code, e.g. RENT_HOUSING",
    "merchant_name": "Merchant",
}
DERIVED_COLUMNS = {
    "parent_category": "Text after the last underscore of the category code, e.g. HOUSING",
    "subcategory": "Text before the last underscore, e.g. RENT",
    "month": "Calendar month, YYYY-MM",
}
USER_ID_RE = re.compile(r"^usr_[a-z0-9]{8}$")


class DataValidationError(ValueError):
    pass


def load_transactions(path: str, sheet_name: str = "Transactions") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise DataValidationError(f"missing columns: {sorted(missing)}")
    out = df[list(REQUIRED_COLUMNS)].copy()
    out["user_id"] = out["user_id"].astype(str).str.strip()
    out["user_name"] = out["user_name"].astype(str).str.strip()
    out["merchant_name"] = out["merchant_name"].astype(str).str.strip()
    out["transaction_date"] = pd.to_datetime(out["transaction_date"], errors="coerce").dt.normalize()
    out["transaction_amount"] = pd.to_numeric(out["transaction_amount"], errors="coerce")
    out["transaction_category_detail"] = out["transaction_category_detail"].astype(str).str.strip().str.upper()
    bad = out["transaction_date"].isna() | out["transaction_amount"].isna()
    out = out.loc[~bad].copy()
    out["transaction_amount"] = out["transaction_amount"].round().astype("int64")
    split = out["transaction_category_detail"].str.rsplit("_", n=1)
    out["parent_category"] = split.str[-1]
    out["subcategory"] = split.apply(lambda parts: parts[0] if len(parts) > 1 else parts[-1])
    out["month"] = out["transaction_date"].dt.strftime("%Y-%m")
    return out.sort_values(["user_id", "transaction_date"]).reset_index(drop=True)


@dataclass(frozen=True)
class UserData:
    """One user's rows plus the dataset clock. The only thing tools can see."""

    user_id: str
    user_name: str
    df: pd.DataFrame
    today: pd.Timestamp
    data_start: pd.Timestamp

    @property
    def spend(self) -> pd.DataFrame:
        return self.df[self.df["transaction_amount"] > 0]

    @property
    def income(self) -> pd.DataFrame:
        return self.df[self.df["transaction_amount"] < 0]


class TransactionStore:
    def __init__(self, df: pd.DataFrame):
        self._df = prepare(df)
        if self._df.empty:
            raise DataValidationError("no valid transactions")
        # "Today" is the latest date in the whole dataset (31 Dec 2025).
        self.today: pd.Timestamp = self._df["transaction_date"].max()
        self.data_start: pd.Timestamp = self._df["transaction_date"].min()
        self._by_user = {uid: g.reset_index(drop=True) for uid, g in self._df.groupby("user_id")}
        self._names = {uid: g["user_name"].iloc[0] for uid, g in self._by_user.items()}
        self.version = hashlib.sha256(
            pd.util.hash_pandas_object(self._df, index=False).values.tobytes()
        ).hexdigest()[:16]

    # --- isolation boundary -------------------------------------------------
    def has_user(self, user_id: str) -> bool:
        return isinstance(user_id, str) and user_id in self._by_user

    def user_data(self, user_id: str) -> UserData:
        if not self.has_user(user_id):
            raise KeyError("unknown user")
        return UserData(
            user_id=user_id,
            user_name=self._names[user_id],
            df=self._by_user[user_id].copy(),
            today=self.today,
            data_start=self.data_start,
        )

    # --- metadata for guardrails and log redaction (no rows leave here) -----
    @property
    def user_ids(self) -> list[str]:
        return list(self._by_user)

    def user_names(self) -> dict[str, str]:
        return dict(self._names)

    def merchant_names(self) -> list[str]:
        return sorted(self._df["merchant_name"].unique())

    def parent_categories(self) -> list[str]:
        return sorted(self._df["parent_category"].unique())
