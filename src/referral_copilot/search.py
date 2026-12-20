"""Hybrid ranking: skill coverage + TF-IDF similarity + seniority fit + location fit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .jd import JobSpec
from .skills import adjacent


def _coverage(job: JobSpec, have: set[str], relax_level: int):
    matched = [s for s in job.required if s in have]
    adj = [s for s in job.required if s not in have and relax_level >= 1 and adjacent(s) & have]
    req_cov = (len(matched) + 0.5 * len(adj)) / len(job.required) if job.required else None
    pref_cov = (sum(s in have for s in job.preferred) / len(job.preferred)) if job.preferred else None
    if req_cov is not None and pref_cov is not None:
        cov = 0.8 * req_cov + 0.2 * pref_cov
    else:
        cov = req_cov if req_cov is not None else (pref_cov or 0.0)
    missing = [s for s in job.required if s not in have and s not in adj]
    return cov, matched, adj, missing


def _location_fit(job: JobSpec, cand_loc: str) -> float:
    if not job.location or job.remote:
        return 0.5
    if not cand_loc:
        return 0.5
    return 1.0 if job.location in cand_loc.lower() else 0.0


def search(job: JobSpec, silver: pd.DataFrame, index: dict, relax_level: int = 0,
           k: int = 25, require_location: bool = False) -> list[dict]:
    query = job.text
    if relax_level >= 1:
        extra = {a for s in job.required for a in adjacent(s)}
        query += " " + " ".join(sorted(extra))
    sims = (index["matrix"] @ index["vectorizer"].transform([query]).T).toarray().ravel()
    sem = sims / sims.max() if sims.size and sims.max() > 0 else sims

    out = []
    for i, row in enumerate(silver.itertuples(index=False)):
        have = set(row.skills.split("|")) if row.skills else set()
        cov, matched, adj, missing = _coverage(job, have, relax_level)
        sen = 0.5
        if job.seniority is not None and not pd.isna(row.seniority):
            sen = 1 - min(abs(job.seniority - row.seniority), 3) / 3
        loc = _location_fit(job, row.location)
        if require_location and loc == 0.0:
            continue
        comps = {"skills": cov, "semantic": float(sem[i]), "seniority": sen, "location": loc}
        score = sum(config.WEIGHTS[k_] * v for k_, v in comps.items())
        out.append({
            "id": row.id, "name": row.name, "company": row.company, "position": row.position,
            "url": row.url, "location": row.location, "github": row.github, "notes": row.notes,
            "skills": sorted(have), "score": round(score, 4),
            "components": {k_: round(v, 3) for k_, v in comps.items()},
            "matched": matched, "adjacent_matched": adj, "missing": missing,
        })
    out.sort(key=lambda c: (-c["score"], -c["components"]["semantic"]))
    return out[:k]
