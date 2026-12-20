"""External tools the agent may call. Official/public APIs only."""
from __future__ import annotations

import json
import urllib.request
from collections import Counter


def github_lookup(handle: str, timeout: float = 8.0) -> dict | None:
    """Languages used in a person's public repos (official GitHub API). None on any failure."""
    url = f"https://api.github.com/users/{handle}/repos?per_page=30&sort=pushed"
    req = urllib.request.Request(url, headers={"User-Agent": "referral-copilot", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            repos = json.loads(r.read().decode())
    except Exception:
        return None
    langs = Counter(r["language"].lower() for r in repos if r.get("language"))
    return {"handle": handle, "languages": [l for l, _ in langs.most_common()], "repos": len(repos)}
