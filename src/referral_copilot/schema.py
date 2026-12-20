"""Schema contract and row-level validation for incoming connection exports."""
from __future__ import annotations

import re

import pandas as pd


class SchemaError(ValueError):
    """The file is not a connections export we can read at all (e.g. missing required headers)."""


class DataQualityError(ValueError):
    """The batch parsed but is too dirty to load; nothing was written to the lakehouse."""


COLUMN_MAP = {
    "first name": "first", "last name": "last", "url": "url", "email address": "email",
    "company": "company", "position": "position", "connected on": "connected_on",
    "skills": "skills_raw", "location": "location", "notes": "notes", "github": "github",
}
TEXT_COLS = ["first", "last", "url", "email", "company", "position", "connected_on",
             "skills_raw", "location", "notes", "github"]
REQUIRED_HEADERS = {"first name", "last name"}

_URL = re.compile(r"^https?://\S+$", re.I)
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def check_headers(columns: list[str]) -> list[str]:
    """Raise if required headers are missing; return the unknown (ignored) columns."""
    lowered = {c.strip().lower() for c in columns}
    missing = REQUIRED_HEADERS - lowered
    if missing:
        raise SchemaError(f"Missing required column(s): {sorted(missing)}. Found: {sorted(lowered)}")
    return [c for c in columns if c.strip().lower() not in COLUMN_MAP]


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename to canonical columns, keep only known ones, everything as stripped text."""
    df = raw.rename(columns=lambda c: COLUMN_MAP.get(c.strip().lower(), c.strip().lower()))
    out = pd.DataFrame(index=df.index)
    for c in TEXT_COLS:
        out[c] = df[c].astype(str).str.strip() if c in df else ""
    return out


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split a cleaned frame into (valid, rejected, warnings).

    Reject (row cannot be used):  missing_name, invalid_url
    Warn + repair (row is kept):  invalid email -> cleared, unparseable date -> cleared
    """
    name = (df["first"] + " " + df["last"]).str.strip()
    reason = pd.Series("", index=df.index)
    reason[name == ""] = "missing_name"
    bad_url = (df["url"] != "") & ~df["url"].str.match(_URL.pattern, case=False)
    reason[(reason == "") & bad_url] = "invalid_url"

    rejected = df[reason != ""].copy()
    rejected["_reject_reason"] = reason[reason != ""]
    valid = df[reason == ""].copy()

    warnings = {"email_cleared": 0, "bad_date_cleared": 0}
    bad_email = (valid["email"] != "") & ~valid["email"].str.match(_EMAIL.pattern)
    warnings["email_cleared"] = int(bad_email.sum())
    valid.loc[bad_email, "email"] = ""

    parsed = pd.to_datetime(valid["connected_on"], format="%d %b %Y", errors="coerce")
    bad_date = (valid["connected_on"] != "") & parsed.isna()
    warnings["bad_date_cleared"] = int(bad_date.sum())
    valid["connected_on"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return valid, rejected, warnings
