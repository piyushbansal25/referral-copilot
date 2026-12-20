"""Tunable knobs. Keep them here so evals can sweep them."""

GOOD_THRESHOLD = 0.50   # score at/above which a candidate counts as a good match
MIN_GOOD = 3            # how many good matches the agent wants before stopping
MAX_RELAX = 2           # how many times the agent may loosen the search
MAX_STEPS = 8           # hard cap on evaluate visits (infinite-loop guard)
TOP_K = 5               # candidates shown to the referrer

WEIGHTS = {"skills": 0.50, "semantic": 0.30, "seniority": 0.10, "location": 0.10}
