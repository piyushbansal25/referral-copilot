"""Text normalisation: whitespace, name casing, and a canonical company key for grouping."""
from __future__ import annotations

import re

import pandas as pd

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)
_LEGAL = re.compile(r"\b(incorporated|inc|corporation|corp|limited|ltd|private|pvt|llp|llc|company|co|gmbh|plc)\b")


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).translate(_ZERO_WIDTH)).strip()


def clean_name(s: str) -> str:
    s = clean_text(s)
    return s.title() if s and (s.islower() or s.isupper()) else s


def clean_company(s: str) -> str:
    return clean_text(s).rstrip(".,")


def company_key(s: str) -> str:
    """'ACME Corporation', 'Acme Corp.' and 'acme' all map to 'acme'."""
    t = re.sub(r"[^a-z0-9& ]+", " ", clean_text(s).lower())
    return re.sub(r"\s+", " ", _LEGAL.sub(" ", t)).strip()


def clean_frame(std: pd.DataFrame) -> pd.DataFrame:
    df = std.copy()
    for c in ("first", "last"):
        df[c] = df[c].map(clean_name)
    df["company"] = df["company"].map(clean_company)
    for c in ("position", "notes", "location", "skills_raw", "github"):
        df[c] = df[c].map(clean_text)
    df["url"] = df["url"].str.strip()
    df["email"] = df["email"].str.strip().str.lower()
    df["company_key"] = df["company"].map(company_key)
    return df
