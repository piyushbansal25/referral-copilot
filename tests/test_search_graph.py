import json

from conftest import JD, ROOT
from referral_copilot import config
from referral_copilot.explain import faithful
from referral_copilot.graph import build_graph, rule_policy, run
from referral_copilot.jd import parse_jd
from referral_copilot.search import search

LABELS = json.loads((ROOT / "evals/labels.json").read_text())["data_engineer_senior.txt"]


def test_search_surfaces_relevant_people_and_no_pii(ctx):
    res = search(parse_jd(JD), ctx.silver, ctx.index, k=5)
    assert sum(LABELS.get(c["id"], 0) >= 2 for c in res) >= 4
    assert "email" not in res[0]


def test_end_to_end_automatic_run(ctx):
    res = run(build_graph(ctx), JD, top_k=3)
    assert len(res["final"]) == 3 and all(c["approved"] for c in res["final"])
    nodes = [t["node"] for t in res["trace"]]
    assert nodes[0] == "parse_jd" and nodes[-1] == "finalize" and "explain" in nodes


def test_every_explanation_cites_real_evidence(ctx):
    res = run(build_graph(ctx), JD, top_k=5)
    assert all(faithful(c["explanation"], c["evidence"]) for c in res["candidates"])


def test_vague_jd_pauses_to_ask_then_waits_for_approval(ctx):
    seen = []

    def prompt(p):
        seen.append(p["type"])
        return "python, sql" if p["type"] == "ask_user" else "none"

    res = run(build_graph(ctx), "Engineer\nWe need someone great.", prompt=prompt)
    assert seen[0] == "ask_user" and seen[-1] == "approval"
    assert res["job"]["required"] == ["python", "sql"]
    assert not any(c["approved"] for c in res["final"])


def test_loop_is_bounded(ctx):
    jd = "Engineer\nRequirements:\n- Golang\n- Tableau\n- Ansible\n- GraphQL\n- MLflow\n- MongoDB\n"
    res = run(build_graph(ctx), jd)
    assert sum(t["node"] == "evaluate" for t in res["trace"]) <= config.MAX_RELAX + 1
    assert res["relax_level"] <= config.MAX_RELAX


def test_rule_policy_branches():
    job = {"required": ["python", "sql", "dbt"]}
    good = [{"score": 0.6, "github": ""}] * 3
    assert rule_policy({"job": job, "candidates": good}) == "done"
    weak = {"job": job, "candidates": [{"score": 0.2, "github": ""}], "relax_level": 0}
    assert rule_policy(weak) == "refine"
    assert rule_policy({**weak, "relax_level": config.MAX_RELAX}) == "done"
    assert rule_policy({"job": {"required": ["python"]}, "interactive": True, "candidates": []}) == "ask_user"
    border = {"job": job, "candidates": [{"score": 0.55, "github": "h"}] * 3}
    assert rule_policy(border) == "verify"
    assert rule_policy({**border, "verified": True}) == "done"
    assert rule_policy(border, github_enabled=False) == "done"
