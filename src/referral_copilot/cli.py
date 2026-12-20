"""CLI: ingest your connections export, then match a job description against it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config
from .graph import Context, build_graph, run
from .ingest import Workspace, ingest, load_workspace, runs
from .schema import DataQualityError, SchemaError
from .llm import LLM


def _prompt(payload: dict):
    if payload["type"] == "ask_user":
        return input(f"\n? {payload['question']}\n> ")
    print("\nDrafts awaiting your approval (nothing is sent automatically):")
    for i, d in enumerate(payload["drafts"], 1):
        print(f"\n[{i}] To: {d['name']}\n{d['message']}")
    return input("\nApprove which? (numbers like 1,3 / all / none)\n> ").strip()


def _parse_answer(ans):
    if not isinstance(ans, str):
        return ans
    a = ans.strip().lower()
    if a in ("all", "none", ""):
        return a
    return [int(x) for x in a.replace(" ", "").split(",") if x.isdigit()]


def cmd_ingest(args) -> int:
    try:
        report = ingest(args.connections, Workspace(args.workdir), force=args.force,
                        max_reject_rate=args.max_reject_rate)
    except (DataQualityError, SchemaError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


def cmd_runs(args) -> int:
    r = runs(Workspace(args.workdir))
    if r.empty:
        print("No runs yet.")
        return 0
    cols = ["started_at", "status", "source_file", "rows_in", "rows_rejected", "silver_inserted",
            "silver_updated", "silver_changed", "silver_total", "duration_ms"]
    print(r[cols].to_string(index=False))
    return 0


def cmd_match(args) -> int:
    ws = Workspace(args.workdir)
    silver, index = load_workspace(ws)
    llm = LLM() if args.llm else None
    if args.llm and not llm.available:
        print("No ANTHROPIC_API_KEY (or anthropic not installed): using rule-based fallbacks.", file=sys.stderr)
    graph = build_graph(Context(silver=silver, index=index, llm=llm))
    jd_text = Path(args.jd).read_text() if args.jd else sys.stdin.read()

    def prompt(payload):
        answer = _prompt(payload)
        # only approval answers are numbers/keywords; ask_user answers are free text
        return _parse_answer(answer) if payload["type"] == "approval" else answer

    result = run(graph, jd_text, prompt=None if args.yes else prompt, top_k=args.top_k,
                 referrer=args.referrer, use_llm=args.llm)

    job = result["job"]
    print(f"\nRole: {job['title']} | required: {', '.join(job['required']) or '-'}")
    for i, c in enumerate(result["final"], 1):
        mark = "approved" if c["approved"] else "not approved"
        print(f"\n{i}. {c['name']}  ({c['position']} @ {c['company']})  score {c['score']:.2f}  [{mark}]")
        print(f"   {c['explanation']}")
    if args.trace:
        print("\nTrace:")
        for t in result["trace"]:
            print(f"  {t['node']:<10} {t['ms']:>7} ms  {t['note']}")
        if llm and llm.available:
            print(f"  LLM usage: {llm.usage}")
    if args.out:
        Path(args.out).write_text(json.dumps(result["final"], indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="referral-copilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest", help="load a LinkedIn Connections.csv into the workspace")
    i.add_argument("--connections", required=True)
    i.add_argument("--workdir", default="workspace")
    i.add_argument("--force", action="store_true")
    i.add_argument("--max-reject-rate", type=float, default=0.30,
                   help="refuse the whole batch if more than this share of rows is rejected")
    i.set_defaults(fn=cmd_ingest)
    rn = sub.add_parser("runs", help="show the load history / data-quality log")
    rn.add_argument("--workdir", default="workspace")
    rn.set_defaults(fn=cmd_runs)
    m = sub.add_parser("match", help="rank your connections for a job description")
    m.add_argument("--jd", help="path to a job description text file (default: stdin)")
    m.add_argument("--workdir", default="workspace")
    m.add_argument("--top-k", type=int, default=config.TOP_K)
    m.add_argument("--referrer", default="", help="your name, used to sign drafts")
    m.add_argument("--yes", action="store_true", help="non-interactive: no questions, approve all drafts")
    m.add_argument("--llm", action="store_true", help="use Claude for parsing/decisions/explanations if a key is set")
    m.add_argument("--trace", action="store_true")
    m.add_argument("--out", help="write final results JSON here")
    m.set_defaults(fn=cmd_match)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
