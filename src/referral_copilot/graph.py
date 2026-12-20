"""LangGraph state graph: parse -> search -> evaluate <-> (refine | verify | ask_user) -> explain -> draft -> approval."""
from __future__ import annotations

import functools
import operator
import time
import uuid
from dataclasses import dataclass
from typing import Annotated, Callable, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import config
from .explain import build_evidence, draft_outreach, explain_candidate
from .jd import JobSpec, parse_jd
from .llm import LLM
from .search import search
from .skills import extract_skills
from .tools import github_lookup


class State(TypedDict, total=False):
    jd_text: str
    job: dict
    candidates: list
    relax_level: int
    iterations: int
    decision: str
    asked: bool
    verified: bool
    interactive: bool
    use_llm: bool
    auto_approve: bool
    top_k: int
    referrer: str
    drafts: list
    approved_ids: list
    final: list
    trace: Annotated[list, operator.add]


@dataclass
class Context:
    silver: pd.DataFrame
    index: dict
    llm: LLM | None = None
    github: Callable[[str], dict | None] | None = github_lookup


def traced(name: str):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(state):
            t0 = time.perf_counter()
            out = fn(state)
            note = out.pop("_note", "")
            out["trace"] = [{"node": name, "ms": round((time.perf_counter() - t0) * 1000, 1), "note": note}]
            return out
        return wrapper
    return deco


# ---- decision policy (pure functions, unit-testable) -------------------------------------------

def borderline(cands: list[dict]) -> list[dict]:
    return [c for c in cands[:10] if c.get("github") and abs(c["score"] - config.GOOD_THRESHOLD) <= 0.15]


def rule_policy(state: dict, github_enabled: bool = True) -> str:
    job, cands = state["job"], state.get("candidates", [])
    if state.get("interactive") and not state.get("asked") and len(job["required"]) < 2:
        return "ask_user"
    good = [c for c in cands if c["score"] >= config.GOOD_THRESHOLD]
    if len(good) >= config.MIN_GOOD:
        if github_enabled and not state.get("verified") and borderline(cands):
            return "verify"
        return "done"
    if state.get("relax_level", 0) < config.MAX_RELAX:
        return "refine"
    return "done"


def decide(state: dict, ctx: Context, llm: LLM | None) -> str:
    rule = rule_policy(state, github_enabled=ctx.github is not None)
    if llm is not None and state.get("use_llm"):
        allowed = ["done"]
        if state.get("relax_level", 0) < config.MAX_RELAX:
            allowed.append("refine")
        if ctx.github is not None and not state.get("verified") and borderline(state.get("candidates", [])):
            allowed.append("verify")
        if state.get("interactive") and not state.get("asked"):
            allowed.append("ask_user")
        cands = state.get("candidates", [])
        summary = {
            "required_skills": state["job"]["required"], "relax_level": state.get("relax_level", 0),
            "top_scores": [c["score"] for c in cands[:8]], "good_threshold": config.GOOD_THRESHOLD,
            "min_good": config.MIN_GOOD,
        }
        try:
            d = llm.decide(summary, allowed)
            if d in allowed:
                return d
        except Exception:
            pass
    return rule


def route(state: dict) -> str:
    if state.get("iterations", 0) >= config.MAX_STEPS:
        return "explain"
    return "explain" if state["decision"] == "done" else state["decision"]


def _normalize_approval(resp, drafts: list[dict]) -> list[str]:
    ids = [d["id"] for d in drafts]
    if resp in (None, "", "none", [], False):
        return []
    if resp in ("all", True):
        return ids
    picked = []
    for r in resp if isinstance(resp, (list, tuple)) else [resp]:
        if isinstance(r, int) and 1 <= r <= len(ids):
            picked.append(ids[r - 1])
        elif str(r) in ids:
            picked.append(str(r))
    return picked


# ---- graph -------------------------------------------------------------------------------------

def build_graph(ctx: Context):
    llm = ctx.llm if ctx.llm is not None and ctx.llm.available else None

    @traced("parse_jd")
    def parse_node(state):
        job = parse_jd(state["jd_text"], llm if state.get("use_llm") else None)
        return {"job": job.to_dict(), "relax_level": 0, "iterations": 0, "asked": False, "verified": False,
                "_note": f"{len(job.required)} required / {len(job.preferred)} preferred skills"}

    @traced("search")
    def search_node(state):
        job, relax = JobSpec.from_dict(state["job"]), state.get("relax_level", 0)
        cands = search(job, ctx.silver, ctx.index, relax_level=relax, k=25)
        top = cands[0]["score"] if cands else None
        return {"candidates": cands, "_note": f"relax={relax}, top score={top}"}

    @traced("evaluate")
    def evaluate_node(state):
        d = decide(state, ctx, llm)
        good = sum(c["score"] >= config.GOOD_THRESHOLD for c in state.get("candidates", []))
        return {"decision": d, "iterations": state.get("iterations", 0) + 1, "_note": f"{good} good matches -> {d}"}

    @traced("refine")
    def refine_node(state):
        return {"relax_level": state.get("relax_level", 0) + 1, "_note": "added adjacent skills, partial credit on"}

    @traced("verify")
    def verify_node(state):
        wanted, cands, checked = state["job"]["required"], [dict(c) for c in state["candidates"]], 0
        for c in borderline(cands):
            info = ctx.github(c["github"]) if ctx.github else None
            checked += 1
            if not info:
                continue
            langs = set(extract_skills(" ".join(info.get("languages", []))))
            gained = [s for s in wanted if s in langs and s not in c["matched"]]
            if gained:
                c["score"] = round(min(1.0, c["score"] + min(0.1, 0.05 * len(gained))), 4)
                c["matched"] = c["matched"] + gained
                c["missing"] = [m for m in c["missing"] if m not in gained]
            c["verification"] = {"source": "github", "languages": sorted(langs)}
        cands.sort(key=lambda c: -c["score"])
        return {"candidates": cands, "verified": True, "_note": f"checked {checked} profiles"}

    @traced("ask_user")
    def ask_node(state):
        n = len(state["job"]["required"])
        answer = interrupt({"type": "ask_user", "question":
                            f"I only found {n} must-have skill(s) in this job description. "
                            "Which skills are essential? (comma-separated)"})
        job = dict(state["job"])
        extra = extract_skills(str(answer))
        job["required"] = list(dict.fromkeys(job["required"] + extra))
        return {"job": job, "asked": True, "relax_level": 0, "_note": f"user added {extra}"}

    @traced("explain")
    def explain_node(state):
        job, k = JobSpec.from_dict(state["job"]), state.get("top_k", config.TOP_K)
        out = []
        for c in state["candidates"][:k]:
            ev = build_evidence(c, job)
            out.append({**c, "evidence": ev,
                        "explanation": explain_candidate(c, job, ev, llm if state.get("use_llm") else None)})
        return {"candidates": out, "_note": f"explained {len(out)} candidates"}

    @traced("draft")
    def draft_node(state):
        job = JobSpec.from_dict(state["job"])
        drafts = [{"id": c["id"], "name": c["name"],
                   "message": draft_outreach(c, job, state.get("referrer", ""), llm if state.get("use_llm") else None)}
                  for c in state["candidates"]]
        return {"drafts": drafts, "_note": f"{len(drafts)} drafts (nothing is sent)"}

    @traced("approval")
    def approval_node(state):
        drafts = state.get("drafts", [])
        if state.get("auto_approve") or not drafts:
            ids = [d["id"] for d in drafts]
        else:
            ids = _normalize_approval(interrupt({"type": "approval", "drafts": drafts}), drafts)
        return {"approved_ids": ids, "_note": f"{len(ids)}/{len(drafts)} approved"}

    @traced("finalize")
    def finalize_node(state):
        by_id = {d["id"]: d["message"] for d in state.get("drafts", [])}
        approved = set(state.get("approved_ids", []))
        final = [{"id": c["id"], "name": c["name"], "company": c["company"], "position": c["position"],
                  "url": c["url"], "score": c["score"], "explanation": c["explanation"],
                  "draft": by_id.get(c["id"], ""), "approved": c["id"] in approved}
                 for c in state["candidates"]]
        return {"final": final, "_note": f"{len(final)} results"}

    g = StateGraph(State)
    for name, fn in [("parse_jd", parse_node), ("search", search_node), ("evaluate", evaluate_node),
                     ("refine", refine_node), ("verify", verify_node), ("ask_user", ask_node),
                     ("explain", explain_node), ("draft", draft_node), ("approval", approval_node),
                     ("finalize", finalize_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "parse_jd")
    g.add_edge("parse_jd", "search")
    g.add_edge("search", "evaluate")
    g.add_conditional_edges("evaluate", route, {k: k for k in ("explain", "refine", "verify", "ask_user")})
    g.add_edge("refine", "search")
    g.add_edge("verify", "evaluate")
    g.add_edge("ask_user", "search")
    g.add_edge("explain", "draft")
    g.add_edge("draft", "approval")
    g.add_edge("approval", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())


def run(graph, jd_text: str, *, prompt: Callable[[dict], object] | None = None, top_k: int = config.TOP_K,
        referrer: str = "", use_llm: bool = False) -> dict:
    """Run to completion. With `prompt`, the agent may ask questions and wait for approval;
    without it the run is fully automatic (used by evals and tests)."""
    interactive = prompt is not None
    state = {"jd_text": jd_text, "top_k": top_k, "referrer": referrer, "use_llm": use_llm,
             "interactive": interactive, "auto_approve": not interactive}
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(state, cfg)
    while result.get("__interrupt__"):
        answer = prompt(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=answer), cfg)
    return result
