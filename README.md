# Referral Copilot

An agentic copilot that ranks the people **in your own network** for a job opening, explains each match with
cited evidence, and drafts outreach for you to approve. Nothing is ever sent automatically.

## Why your own connections (and not scraping)

Scraping LinkedIn violates its terms and raises privacy-law issues (DPDP / GDPR). This project only uses data the
user owns or has consent for: LinkedIn's own *Connections.csv* data export, optional extra columns you add
(skills, location, notes, GitHub), and official public APIs.

**Honest limitation:** LinkedIn's export has only name, company, position and connected date. Skill evidence is
therefore thin unless you enrich the CSV (add `Skills`, `Location`, `Notes` columns) or add resumes later.

## Quickstart

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"            # add ",llm" for the optional Claude integration
python scripts/make_sample_data.py    # clean synthetic connections + JDs + labels
python scripts/make_messy_data.py     # two messy exports for the lakehouse (Component 1)
referral-copilot ingest --connections data/sample/exports/export_2025_01.csv
referral-copilot ingest --connections data/sample/exports/export_2025_06.csv   # incremental merge
referral-copilot runs                 # load history / data-quality log
referral-copilot match --jd data/sample/jds/data_engineer_senior.txt --trace --referrer "Your Name"
python evals/run_eval.py              # ranking evals (synthetic)
pytest                                # 20 tests
```

Use your own data: export *Connections.csv* from LinkedIn (Settings -> Data privacy -> Get a copy of your data)
and point `--connections` at it.

## How it works

```
JD -> parse_jd -> search -> evaluate --done--> explain -> draft -> approval -> finalize
                              |  ^
                              |  +-- refine (relax filters, add adjacent skills) -> search
                              +----- verify (GitHub API on borderline candidates) -> evaluate
                              +----- ask_user (JD too vague; LangGraph interrupt) -> search
```

| Step | Kind | Notes |
|---|---|---|
| parse_jd, search, draft | fixed workflow | deterministic, unit-tested |
| evaluate | decision point | rule policy by default; Claude can pick the next step with `--llm` (falls back to rules on any error) |
| explain | RAG | evidence chunks per candidate (`[E1]`...); explanations must cite real evidence or fall back to a template |
| ask_user, approval | human in the loop | LangGraph `interrupt` + checkpointer, so runs pause and resume |

## Component 1: data foundation (Delta lakehouse)

Everything is a Delta table under `workspace/` (via `deltalake`, no Spark needed locally):

| Table | Contents |
|---|---|
| `bronze` | every row exactly as received (standardised column names only) + `_batch_id`, `_source_file`, `_source_digest`, `_ingested_at` |
| `silver` | cleaned, validated, deduplicated candidates, **MERGE-upserted by id across batches** |
| `quarantine` | rejected rows with `_reject_reason` |
| `runs` | one row per load attempt: `loaded` / `failed_dq` / `failed_schema` + counts, warnings, duration |
| `gold/index.joblib` | TF-IDF index built from silver (replaced by embeddings in Component 3) |

Rules (all covered by tests):
- **Schema contract:** `First Name` and `Last Name` headers are required (else `SchemaError`); unknown columns are ignored and reported.
- **Reject** (to quarantine): missing name, URL that is not `http(s)://`. **Repair + warn:** malformed email or date is cleared.
- **Normalisation:** whitespace and zero-width characters, name casing, and a `company_key` so "Acme Corp.", "ACME Corporation" and "acme" group together.
- **Quality gate:** if more than `--max-reject-rate` (default 30%) of a batch is rejected, or nothing is valid, the batch is refused, **nothing is written except a `runs` row**, and the CLI exits with code 2.
- **Idempotent:** the same file (by SHA-256) is skipped; `--force` reloads without duplicating people.
- **Incremental merge:** a later, thinner export (plain LinkedIn, no Skills/Location/Notes) updates facts such as the job title but **does not erase earlier enrichment**; skills are unioned. The run log reports inserted / updated / actually-changed counts.

Known limits: the enrichment reconciliation is done in pandas before the Delta MERGE (fine for thousands of
contacts; at larger scale it becomes a SQL MERGE with COALESCE). `company_key` is a heuristic. Bronze and
quarantine hold raw personal data, so keep the workspace on your own machine and out of git. The Databricks port
of this component is not done yet.

## Eval results (synthetic data: read this before quoting numbers)

`evals/run_eval.py`, 6 job descriptions, 200 synthetic candidates, labels generated alongside the data:

| system | P@5 | NDCG@5 |
|---|---|---|
| keyword only | 0.967 | 0.939 |
| tf-idf only | 1.000 | 0.821 |
| hybrid score | 1.000 | 0.889 |
| hybrid + agent loop | 1.000 | 0.877 |

What this does and does not show:
- The labels come from the same generator as the data and only encode skill relevance, not location or seniority
  preference, so the hybrid's extra signals look like noise here. It **does not** show the hybrid beats keyword
  matching, and the refine loop does not help on this data. I did not tune weights against these labels.
- It is a working harness. The meaningful step is replacing `labels.json` with ~100+ hand-labelled
  (job, person) pairs from a real network and re-running.

## Not tested here

- The Claude paths (`--llm`: JD parsing, decide, explain, draft) were written but **not run** (no API key in the
  build environment). The rule-based fallbacks are what the tests cover.
- The GitHub `verify` tool is unit-tested at the policy level only, not against the live API.

## Roadmap

1. Real labelled eval set from your own network; tune weights and the good-match threshold on it.
2. Swap TF-IDF for real embeddings (`sentence-transformers`) behind the same index interface.
3. Move bronze/silver/gold to Delta tables on Databricks.
4. Expose search/explain as an MCP server; add Langfuse tracing; Streamlit UI; Docker + CI.
5. Resume uploads (with consent) as a richer evidence source.
