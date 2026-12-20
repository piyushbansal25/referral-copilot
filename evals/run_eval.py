"""Ranking evals on the (synthetic) sample set: keyword vs TF-IDF vs hybrid vs full agent loop."""
import json
import math
import sys
import tempfile
from pathlib import Path

from referral_copilot import config
from referral_copilot.graph import Context, build_graph, run
from referral_copilot.ingest import Workspace, ingest, load_workspace
from referral_copilot.jd import parse_jd
from referral_copilot.search import search

ROOT = Path(__file__).resolve().parents[1]
K = 5


def precision_at_k(ranked, labels, k=K, min_grade=2):
    return sum(labels.get(i, 0) >= min_grade for i in ranked[:k]) / k


def ndcg_at_k(ranked, labels, k=K):
    dcg = sum((2 ** labels.get(i, 0) - 1) / math.log2(r + 2) for r, i in enumerate(ranked[:k]))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def main():
    labels = json.loads((ROOT / "evals" / "labels.json").read_text())
    ws = Workspace(tempfile.mkdtemp())
    ingest(ROOT / "data" / "sample" / "connections_sample.csv", ws)
    silver, index = load_workspace(ws)
    graph = build_graph(Context(silver=silver, index=index, llm=None, github=None))

    systems = {
        "keyword only": lambda job, cands: sorted(cands, key=lambda c: -c["components"]["skills"]),
        "tf-idf only": lambda job, cands: sorted(cands, key=lambda c: -c["components"]["semantic"]),
        "hybrid score": lambda job, cands: cands,
    }
    rows = {name: [] for name in [*systems, "hybrid + agent loop"]}
    loops = []
    for jd_file, lab in labels.items():
        text = (ROOT / "data" / "sample" / "jds" / jd_file).read_text()
        job = parse_jd(text)
        base = search(job, silver, index, relax_level=0, k=len(silver))
        for name, fn in systems.items():
            ids = [c["id"] for c in fn(job, base)]
            rows[name].append((precision_at_k(ids, lab), ndcg_at_k(ids, lab)))
        res = run(graph, text)
        ids = [c["id"] for c in res["final"]]
        rows["hybrid + agent loop"].append((precision_at_k(ids, lab), ndcg_at_k(ids, lab)))
        loops.append(sum(t["node"] == "evaluate" for t in res["trace"]))

    print(f"\nEval on SYNTHETIC data: {len(labels)} JDs, {len(silver)} candidates, k={K}")
    print(f"{'system':<22}{'P@5':>8}{'NDCG@5':>10}")
    for name, vals in rows.items():
        p = sum(v[0] for v in vals) / len(vals)
        n = sum(v[1] for v in vals) / len(vals)
        print(f"{name:<22}{p:>8.3f}{n:>10.3f}")
    print(f"\nAgent evaluate-steps per JD: {loops}  (1 = accepted first search)")


if __name__ == "__main__":
    sys.exit(main())
