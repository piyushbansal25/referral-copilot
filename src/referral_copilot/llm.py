"""Optional Anthropic wrapper. Everything degrades to rule-based fallbacks without an API key."""
from __future__ import annotations

import json
import os
import re


class LLM:
    def __init__(self, model: str | None = None):
        self.model = model or os.getenv("REFERRAL_MODEL", "claude-sonnet-5-5")
        self.client = None
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                self.client = anthropic.Anthropic()
            except ImportError:
                self.client = None

    @property
    def available(self) -> bool:
        return self.client is not None

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.usage["calls"] += 1
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def complete_json(self, system: str, user: str, max_tokens: int = 700) -> dict:
        text = self.complete(system, user, max_tokens)
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        return json.loads(text)

    def parse_jd(self, text: str) -> dict:
        system = (
            "Extract structured data from a job description. Return ONLY JSON with keys: "
            "title (string), company (string|null), required (list of skill names), "
            "preferred (list of skill names), seniority (integer 0-5 or null; 0 intern, 1 junior, "
            "2 mid, 3 senior, 4 lead/staff, 5 director), location (string|null), remote (boolean)."
        )
        return self.complete_json(system, text)

    def decide(self, summary: dict, allowed: list[str]) -> str:
        system = (
            "You are the evaluator in a candidate-matching agent. Given the search summary, choose the next "
            "step. done = results are good enough; refine = loosen/rewrite the search; verify = check "
            "borderline candidates with tools; ask_user = the job description is too ambiguous. "
            f'Return ONLY JSON: {{"decision": one of {allowed}}}'
        )
        return self.complete_json(system, json.dumps(summary), 100).get("decision", "")

    def explain(self, job_title: str, required: list[str], cand_name: str, evidence: list[dict]) -> str:
        system = (
            "Explain in 2-3 sentences why this person may fit the role. Use ONLY the evidence items "
            "provided and cite them inline like [E1]. Never invent facts. Mention gaps honestly."
        )
        user = json.dumps({"role": job_title, "required_skills": required, "person": cand_name, "evidence": evidence})
        return self.complete(system, user, 300)

    def draft(self, job_title: str, company: str | None, first_name: str, matched: list[str], referrer: str) -> str:
        system = (
            "Write a short, warm message (under 90 words) from a referrer to a contact about a job opening. "
            "Offer to refer them, make it easy to say no, do not promise the job, and do not invent details."
        )
        user = json.dumps({"role": job_title, "company": company, "contact_first_name": first_name,
                           "relevant_skills": matched, "referrer_name": referrer})
        return self.complete(system, user, 250)
