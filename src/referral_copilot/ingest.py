"""Delta lakehouse for connection exports.

bronze      append-only raw rows (as received) + batch metadata
silver      cleaned, validated, deduplicated candidates; MERGE-upserted by id across batches
quarantine  rejected rows with the reason, for inspection
runs        one row per load attempt (loaded / skipped / failed_dq) = the data-quality log
gold        search index built from silver (replaced by embeddings in a later component)

Order of operations: header check -> clean -> validate -> quality gate -> bronze -> quarantine -> silver -> gold.
A batch that fails the gate writes nothing except a `runs` row.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from sklearn.feature_extraction.text import TfidfVectorizer

from .normalize import clean_frame
from .schema import DataQualityError, SchemaError, check_headers, standardize, validate
from .skills import extract_skills, seniority_from_title

DEFAULT_MAX_REJECT_RATE = 0.30
ENRICHMENT_COLS = ["location", "notes", "github"]
SILVER_COLS = ["id", "name", "company", "company_key", "position", "url", "email", "location", "skills",
               "seniority", "github", "notes", "connected_on", "first_seen_at", "updated_at", "_batch_id"]
CHANGE_COLS = ["company_key", "position", "location", "skills"]


@dataclass
class Workspace:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)

    @property
    def bronze(self) -> Path: return self.root / "bronze"
    @property
    def silver(self) -> Path: return self.root / "silver"
    @property
    def quarantine(self) -> Path: return self.root / "quarantine"
    @property
    def runs(self) -> Path: return self.root / "runs"
    @property
    def gold(self) -> Path: return self.root / "gold"

    def ensure(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.gold.mkdir(parents=True, exist_ok=True)


# ---- helpers -----------------------------------------------------------------------------------

def make_id(url: str, name: str, company: str) -> str:
    key = (url or "").strip().lower().rstrip("/") or f"{name.strip().lower()}|{company.strip().lower()}"
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def parse_connections(raw: str) -> pd.DataFrame:
    """LinkedIn's Connections.csv starts with a few 'Notes' lines before the header."""
    lines = raw.lstrip("\ufeff").splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("first name")), 0)
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def merge_skills(raw: str, position: str, notes: str) -> list[str]:
    listed: list[str] = []
    for piece in re.split(r"[,;|\n]", raw or ""):
        piece = piece.strip()
        if piece:
            listed.extend(extract_skills(piece) or [piece.lower()])
    out: list[str] = []
    for s in listed + extract_skills(f"{position} {notes}"):
        if s not in out:
            out.append(s)
    return out


def _exists(path: Path) -> bool:
    return path.exists() and DeltaTable.is_deltatable(str(path))


def _read(path: Path) -> pd.DataFrame:
    return DeltaTable(str(path)).to_pandas(engine="datafusion")


def _append(path: Path, df: pd.DataFrame) -> None:
    # reset_index: a filtered frame has a non-range index that Arrow would store as an extra column,
    # making two appends to the same table disagree on schema.
    write_deltalake(str(path), df.reset_index(drop=True), mode="append")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log_run(ws: Workspace, **rec) -> None:
    base = {"batch_id": "", "started_at": _now(), "status": "", "source_file": "", "source_digest": "",
            "rows_in": 0, "rows_valid": 0, "rows_rejected": 0, "reject_reasons": "{}",
            "deduplicated_in_batch": 0, "silver_inserted": 0, "silver_updated": 0, "silver_changed": 0,
            "silver_total": 0, "pct_with_skills": 0.0, "pct_with_location": 0.0, "warnings": "{}",
            "unknown_columns": "[]", "duration_ms": 0, "message": ""}
    base.update(rec)
    _append(ws.runs, pd.DataFrame([base]))


def runs(ws: Workspace) -> pd.DataFrame:
    return _read(ws.runs).sort_values("started_at").reset_index(drop=True) if _exists(ws.runs) else pd.DataFrame()


def _already_loaded(ws: Workspace, digest: str) -> bool:
    r = runs(ws)
    return not r.empty and bool(((r["source_digest"] == digest) & (r["status"] == "loaded")).any())


# ---- silver / gold -----------------------------------------------------------------------------

def _build_silver_batch(valid: pd.DataFrame, batch_id: str, now: str) -> tuple[pd.DataFrame, int]:
    df = valid.copy()
    df["name"] = (df["first"] + " " + df["last"]).str.strip()
    df["id"] = [make_id(u, n, c) for u, n, c in zip(df["url"], df["name"], df["company"])]
    before = len(df)
    df = df.drop_duplicates("id", keep="last").copy()          # later row in the file wins
    df["skills"] = ["|".join(merge_skills(s, p, n)) for s, p, n in zip(df["skills_raw"], df["position"], df["notes"])]
    df["seniority"] = pd.array([seniority_from_title(p) for p in df["position"]], dtype="Int64")
    df["first_seen_at"], df["updated_at"], df["_batch_id"] = now, now, batch_id
    return df[SILVER_COLS].reset_index(drop=True), before - len(df)


def _reconcile_with_existing(batch: pd.DataFrame, existing: pd.DataFrame | None) -> tuple[pd.DataFrame, int]:
    """Keep earlier enrichment when a later export is thinner (e.g. a plain LinkedIn export has no
    Skills/Location/Notes columns). Returns the reconciled batch and how many existing rows changed."""
    if existing is None or existing.empty:
        return batch, 0
    old = existing.set_index("id")
    batch = batch.copy()
    changed = 0
    for i, row in batch.iterrows():
        if row["id"] not in old.index:
            continue
        o = old.loc[row["id"]]
        batch.at[i, "first_seen_at"] = o["first_seen_at"]
        for c in ENRICHMENT_COLS:
            if row[c] == "" and o[c] != "":
                batch.at[i, c] = o[c]
        merged = list(dict.fromkeys([s for s in str(row["skills"]).split("|") + str(o["skills"]).split("|") if s]))
        batch.at[i, "skills"] = "|".join(merged)
        if any(str(batch.at[i, c]) != str(o[c]) for c in CHANGE_COLS):
            changed += 1
    return batch, changed


def _write_silver(ws: Workspace, batch: pd.DataFrame) -> tuple[int, int]:
    if not _exists(ws.silver):
        write_deltalake(str(ws.silver), batch)
        return len(batch), 0
    res = (DeltaTable(str(ws.silver))
           .merge(source=pa.Table.from_pandas(batch, preserve_index=False), predicate="t.id = s.id",
                  source_alias="s", target_alias="t")
           .when_matched_update_all().when_not_matched_insert_all().execute())
    return int(res["num_target_rows_inserted"]), int(res["num_target_rows_updated"])


def candidate_doc(row) -> str:
    return f"{row['position']} {row['company']} {str(row['skills']).replace('|', ' ')} {row['notes']}".strip()


def build_index(silver: pd.DataFrame) -> dict:
    silver = silver.sort_values("id").reset_index(drop=True)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    matrix = vec.fit_transform([candidate_doc(r) for _, r in silver.iterrows()])
    return {"vectorizer": vec, "matrix": matrix, "ids": list(silver["id"])}


# ---- public API --------------------------------------------------------------------------------

def ingest(connections_path: str | Path, ws: Workspace, force: bool = False,
           max_reject_rate: float = DEFAULT_MAX_REJECT_RATE) -> dict:
    t0, path, ws_started = time.perf_counter(), Path(connections_path), _now()
    raw = path.read_text(encoding="utf-8-sig")
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    batch_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{digest[:8]}"
    ws.ensure()
    ctx = dict(batch_id=batch_id, started_at=ws_started, source_file=path.name, source_digest=digest)

    if not force and _already_loaded(ws, digest):
        return {"status": "skipped_no_new_data", "source_digest": digest}

    def fail(status: str, message: str, exc: type[Exception], **extra):
        _log_run(ws, **ctx, status=status, message=message, duration_ms=int((time.perf_counter() - t0) * 1000), **extra)
        raise exc(message)

    raw_df = parse_connections(raw)
    try:
        unknown = check_headers(list(raw_df.columns))
    except SchemaError as e:
        fail("failed_schema", str(e), SchemaError)

    std = standardize(raw_df)
    valid, rejected, warns = validate(clean_frame(std))
    rows_in, reasons = len(std), rejected["_reject_reason"].value_counts().to_dict() if len(rejected) else {}
    rate = len(rejected) / rows_in if rows_in else 1.0
    stats = dict(rows_in=rows_in, rows_valid=len(valid), rows_rejected=len(rejected),
                 reject_reasons=json.dumps(reasons), warnings=json.dumps(warns), unknown_columns=json.dumps(unknown))
    if rows_in == 0 or valid.empty or rate > max_reject_rate:
        fail("failed_dq", f"Data quality gate: {len(rejected)}/{rows_in} rows rejected ({rate:.0%}, limit "
             f"{max_reject_rate:.0%}) {reasons}. Nothing was loaded.", DataQualityError, **stats)

    now = _now()
    bronze = std.copy()
    bronze["_batch_id"], bronze["_source_file"], bronze["_source_digest"], bronze["_ingested_at"] = batch_id, path.name, digest, now
    _append(ws.bronze, bronze)
    if len(rejected):
        q = rejected.copy()
        q["_batch_id"], q["_ingested_at"] = batch_id, now
        _append(ws.quarantine, q)

    batch, deduped = _build_silver_batch(valid, batch_id, now)
    existing = _read(ws.silver) if _exists(ws.silver) else None
    batch, changed = _reconcile_with_existing(batch, existing)
    inserted, updated = _write_silver(ws, batch)

    silver = _read(ws.silver)
    joblib.dump(build_index(silver), ws.gold / "index.joblib")
    report = {"status": "loaded", "batch_id": batch_id, "source_digest": digest, **stats,
              "deduplicated_in_batch": deduped, "silver_inserted": inserted, "silver_updated": updated,
              "silver_changed": changed, "silver_total": len(silver),
              "pct_with_skills": round(float((silver["skills"] != "").mean() * 100), 1),
              "pct_with_location": round(float((silver["location"] != "").mean() * 100), 1),
              "duration_ms": int((time.perf_counter() - t0) * 1000), "message": ""}
    _log_run(ws, **ctx, **{k: v for k, v in report.items() if k not in ("batch_id", "source_digest")})
    return report


def load_workspace(ws: Workspace) -> tuple[pd.DataFrame, dict]:
    silver = _read(ws.silver)
    silver["seniority"] = silver["seniority"].astype("float64")
    index = joblib.load(ws.gold / "index.joblib")
    return silver.set_index("id").loc[index["ids"]].reset_index(), index
