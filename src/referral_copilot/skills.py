"""Skill taxonomy: canonical names, aliases, adjacency, seniority helpers."""
from __future__ import annotations

import re

SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "sql": ["sql", "t-sql", "pl/sql"],
    "pyspark": ["pyspark", "apache spark", "spark"],
    "snowflake": ["snowflake"],
    "databricks": ["databricks"],
    "delta lake": ["delta lake", "delta-lake"],
    "airflow": ["airflow"],
    "dbt": ["dbt"],
    "kafka": ["kafka"],
    "etl": ["etl", "elt", "data pipelines", "data pipeline"],
    "data warehousing": ["data warehousing", "data warehouse"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "ci/cd": ["ci/cd", "cicd", "ci cd", "jenkins", "github actions", "gitlab ci"],
    "linux": ["linux"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "react": ["react", "reactjs", "react.js"],
    "typescript": ["typescript"],
    "javascript": ["javascript", "js"],
    "node.js": ["node.js", "nodejs"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "graphql": ["graphql"],
    "java": ["java"],
    "spring boot": ["spring boot", "springboot"],
    "golang": ["golang"],
    "rest apis": ["rest apis", "rest api", "restful"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb"],
    "redis": ["redis"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "machine learning": ["machine learning", "ml"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"],
    "mlflow": ["mlflow"],
    "nlp": ["nlp", "natural language processing"],
    "llm": ["llm", "llms", "large language models", "large language model"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "langchain": ["langchain"],
    "langgraph": ["langgraph"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel"],
}

_ADJ_PAIRS = [
    ("pyspark", "databricks"), ("pyspark", "python"), ("pyspark", "delta lake"),
    ("snowflake", "sql"), ("snowflake", "data warehousing"), ("snowflake", "dbt"),
    ("databricks", "delta lake"), ("databricks", "snowflake"),
    ("airflow", "etl"), ("airflow", "python"), ("dbt", "sql"), ("dbt", "etl"),
    ("etl", "sql"), ("etl", "data warehousing"), ("kafka", "etl"), ("kafka", "aws"),
    ("aws", "azure"), ("aws", "gcp"), ("azure", "gcp"),
    ("docker", "kubernetes"), ("docker", "ci/cd"), ("kubernetes", "terraform"),
    ("terraform", "ansible"), ("terraform", "aws"), ("ci/cd", "ansible"),
    ("prometheus", "grafana"), ("linux", "docker"),
    ("react", "typescript"), ("react", "javascript"), ("react", "html"),
    ("typescript", "javascript"), ("typescript", "node.js"), ("node.js", "javascript"),
    ("html", "css"), ("graphql", "rest apis"),
    ("java", "spring boot"), ("java", "golang"), ("spring boot", "rest apis"),
    ("postgresql", "mysql"), ("postgresql", "sql"), ("mysql", "sql"),
    ("mongodb", "redis"), ("fastapi", "flask"), ("fastapi", "django"),
    ("flask", "django"), ("fastapi", "python"),
    ("pytorch", "tensorflow"), ("pytorch", "machine learning"),
    ("tensorflow", "machine learning"), ("machine learning", "scikit-learn"),
    ("machine learning", "nlp"), ("mlflow", "machine learning"),
    ("llm", "rag"), ("llm", "langchain"), ("llm", "nlp"), ("rag", "langchain"),
    ("langchain", "langgraph"),
    ("power bi", "tableau"), ("power bi", "excel"), ("tableau", "excel"),
]
ADJACENT: dict[str, set[str]] = {}
for _a, _b in _ADJ_PAIRS:
    ADJACENT.setdefault(_a, set()).add(_b)
    ADJACENT.setdefault(_b, set()).add(_a)


def adjacent(skill: str) -> set[str]:
    return ADJACENT.get(skill, set())


def _compile(aliases: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    return re.compile(rf"(?<![a-z0-9+#.])(?:{alts})(?![a-z0-9+#])")


_PATTERNS = {canon: _compile(aliases) for canon, aliases in SKILLS.items()}


def extract_skills(text: str) -> list[str]:
    """Canonical skills mentioned in text, ordered by first appearance."""
    t = (text or "").lower()
    hits = []
    for canon, pat in _PATTERNS.items():
        m = pat.search(t)
        if m:
            hits.append((m.start(), canon))
    return [c for _, c in sorted(hits)]


_LEVELS = [
    (re.compile(r"\b(intern|trainee)\b"), 0),
    (re.compile(r"\b(junior|jr\.?|entry[- ]level|associate)\b"), 1),
    (re.compile(r"\b(senior|sr\.?)\b"), 3),
    (re.compile(r"\b(lead|staff|principal)\b"), 4),
    (re.compile(r"\b(director|head of|vp|vice president)\b"), 5),
]
_ROLE = re.compile(r"\b(engineer|developer|analyst|scientist|architect|programmer|consultant)\b")


def seniority_from_title(title: str) -> int | None:
    """0 intern .. 5 director. Plain 'Engineer' = 2. None if not a technical title."""
    t = (title or "").lower()
    levels = [lvl for pat, lvl in _LEVELS if pat.search(t)]
    if levels:
        return max(levels)
    return 2 if _ROLE.search(t) else None


def years_to_level(years: int) -> int:
    return 5 if years >= 12 else 4 if years >= 8 else 3 if years >= 5 else 2 if years >= 2 else 1
