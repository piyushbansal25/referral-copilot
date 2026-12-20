"""Job description -> structured JobSpec. Heuristic by default, LLM-assisted when available."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .skills import extract_skills, seniority_from_title, years_to_level

_PREF_MARK = re.compile(r"^\W*(nice[- ]to[- ]have|preferred|bonus|good to have|a plus)[^\n]*", re.I | re.M)


@dataclass
class JobSpec:
    title: str
    text: str
    required: list[str] = field(default_factory=list)
    preferred: list[str] = field(default_factory=list)
    seniority: int | None = None
    location: str | None = None
    remote: bool = False
    company: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "JobSpec":
        return cls(**d)


def _heuristic(text: str) -> JobSpec:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = re.sub(r"^(job )?title\s*[:\-]\s*", "", lines[0], flags=re.I) if lines else "Untitled role"

    m = _PREF_MARK.search(text)
    head, tail = (text[: m.start()], text[m.start():]) if m else (text, "")
    required = extract_skills(head)
    preferred = [s for s in extract_skills(tail) if s not in required]

    seniority = seniority_from_title(title)
    if seniority is None or seniority == 2:
        y = re.search(r"(\d+)\s*\+?\s*(?:years|yrs)", text, re.I)
        if y:
            seniority = years_to_level(int(y.group(1)))

    loc = re.search(r"(?:location|based in|office in)\s*[:\-]?\s*([A-Za-z][A-Za-z ,]+)", text, re.I)
    location = loc.group(1).split(",")[0].strip().lower() if loc else None
    comp = re.search(r"^company\s*[:\-]\s*(.+)$", text, re.I | re.M)
    return JobSpec(
        title=title, text=text, required=required, preferred=preferred, seniority=seniority,
        location=location, remote=bool(re.search(r"\bremote\b", text, re.I)),
        company=comp.group(1).strip() if comp else None,
    )


def parse_jd(text: str, llm=None) -> JobSpec:
    job = _heuristic(text)
    if llm is not None and getattr(llm, "available", False):
        try:
            d = llm.parse_jd(text)
            req = extract_skills(", ".join(d.get("required", [])))
            pref = [s for s in extract_skills(", ".join(d.get("preferred", []))) if s not in req]
            if req:
                job.required, job.preferred = req, pref
            if isinstance(d.get("seniority"), int):
                job.seniority = d["seniority"]
            job.title = d.get("title") or job.title
            job.location = (d.get("location") or job.location or "").lower() or None
            job.remote = bool(d.get("remote", job.remote))
            job.company = d.get("company") or job.company
        except Exception:
            pass  # fall back to the heuristic parse
    return job
