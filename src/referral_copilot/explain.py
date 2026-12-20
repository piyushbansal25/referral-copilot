"""RAG-style explanations (grounded in retrieved evidence) and outreach drafts. Never sends anything."""
from __future__ import annotations

import re

from .jd import JobSpec
from .skills import extract_skills


def build_evidence(cand: dict, job: JobSpec) -> list[dict]:
    """Retrieve the evidence chunks an explanation is allowed to rely on."""
    ev = [{"id": "E1", "text": f"{cand.get('position') or 'Role unknown'} at {cand.get('company') or 'company unknown'}"}]
    if cand.get("skills"):
        ev.append({"id": f"E{len(ev) + 1}", "text": "Skills on file: " + ", ".join(cand["skills"][:12])})
    wanted = set(job.required) | set(job.preferred)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cand.get("notes") or "") if s.strip()]
    ranked = sorted(((len(wanted & set(extract_skills(s))), s) for s in sents), reverse=True)
    for n, s in ranked[:2]:
        if n > 0:
            ev.append({"id": f"E{len(ev) + 1}", "text": s})
    return ev


def faithful(text: str, evidence: list[dict]) -> bool:
    """Every claim must cite, and every citation must point at real evidence."""
    cited = set(re.findall(r"\[(E\d+)\]", text))
    return bool(cited) and cited <= {e["id"] for e in evidence}


def template_explanation(cand: dict, job: JobSpec, ev: list[dict]) -> str:
    skills_id = next((e["id"] for e in ev if e["text"].startswith("Skills on file")), None)
    cite = f" [{skills_id}]" if skills_id else ""
    cov = cand["components"]["skills"] if job.required else 1.0
    if cand["score"] >= 0.7 and cov >= 0.8:
        label = "Strong"
    elif cand["score"] >= 0.5 and cov >= 0.5:
        label = "Good"
    else:
        label = "Partial"
    parts = [f"{label} fit ({cand['score']:.0%})."]
    if job.required:
        parts.append(f"Matches {len(cand['matched'])}/{len(job.required)} required skills "
                     f"({', '.join(cand['matched']) or 'none'}){cite}.")
    if cand.get("adjacent_matched"):
        parts.append(f"Has related experience for: {', '.join(cand['adjacent_matched'])}{cite}.")
    if cand["missing"]:
        parts.append(f"Not evidenced: {', '.join(cand['missing'])}.")
    parts.append(f"Currently {cand.get('position') or 'role unknown'} at {cand.get('company') or 'an unknown company'} [E1].")
    for e in ev:
        if e["id"] not in ("E1", skills_id):
            parts.append(f'Note: "{e["text"]}" [{e["id"]}]')
    return " ".join(parts)


def explain_candidate(cand: dict, job: JobSpec, ev: list[dict], llm=None) -> str:
    if llm is not None and getattr(llm, "available", False):
        try:
            text = llm.explain(job.title, job.required, cand["name"], ev)
            if faithful(text, ev):
                return text
        except Exception:
            pass
    return template_explanation(cand, job, ev)


def draft_outreach(cand: dict, job: JobSpec, referrer: str = "", llm=None) -> str:
    first = cand["name"].split()[0]
    if llm is not None and getattr(llm, "available", False):
        try:
            return llm.draft(job.title, job.company, first, cand["matched"][:4], referrer)
        except Exception:
            pass
    skills = ", ".join(cand["matched"][:3])
    where = f" at {job.company}" if job.company else ""
    focus = f" given your background in {skills}" if skills else ""
    sign = f"\n\n{referrer}" if referrer else ""
    art = "an" if job.title[:1].lower() in "aeiou" else "a"
    return (
        f"Hi {first},\n\nHope you're doing well! There's an opening for {art} {job.title}{where} that looks "
        f"like it could be a good match{focus}. If you're open to it, I'm happy to refer you. Just reply "
        f"and I'll share the details.\n\nNo pressure at all if the timing isn't right.{sign}"
    )
