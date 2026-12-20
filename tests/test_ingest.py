import json

import pytest

from referral_copilot.ingest import Workspace, _exists, _read, ingest, load_workspace, runs
from referral_copilot.schema import DataQualityError, SchemaError

HEADER = "First Name,Last Name,URL,Email Address,Company,Position,Connected On\n"
PREAMBLE = 'Notes:\n"When exporting your connection data..."\n\n'

MESSY = PREAMBLE + HEADER + "\n".join([
    "  aarav SHARMA ,,https://www.linkedin.com/in/aarav,aarav@x.com,Acme Corp.,Senior Data Engineer,11 Mar 2023",
    "Aarav,Sharma,https://www.linkedin.com/in/aarav/,,ACME Corporation,Senior Data Engineer,11 Mar 2023",
    ",,https://www.linkedin.com/in/ghost,,Initech,Analyst,01 Jan 2024",
    "Bad,Url,linkedin.com/in/bad,,Initech,Analyst,01 Jan 2024",
    "Priya,Nair,https://www.linkedin.com/in/priya,not-an-email,Globex,Data Analyst,31 Feb 2024",
    "Rohan,Iyer,https://www.linkedin.com/in/rohan,,Globex,Java Developer,02 Feb 2024",
    "Meera,Rao,https://www.linkedin.com/in/meera,,Hooli,ML Engineer,03 Mar 2024",
    "Kabir,Das,https://www.linkedin.com/in/kabir,,Hooli,DevOps Engineer,04 Apr 2024",
]) + "\n"


def _csv(tmp_path, text, name="c.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_clean_validate_dedupe_quarantine(tmp_path):
    ws = Workspace(tmp_path / "ws")
    r = ingest(_csv(tmp_path, MESSY), ws)
    assert (r["rows_in"], r["rows_valid"], r["rows_rejected"]) == (8, 6, 2)
    assert json.loads(r["reject_reasons"]) == {"missing_name": 1, "invalid_url": 1}
    assert r["deduplicated_in_batch"] == 1 and r["silver_total"] == 5
    assert json.loads(r["warnings"]) == {"email_cleared": 1, "bad_date_cleared": 1}

    silver = _read(ws.silver)
    aarav = silver[silver["name"] == "Aarav Sharma"].iloc[0]       # name casing repaired
    assert aarav["company_key"] == "acme"                          # 'Acme Corp.' / 'ACME Corporation'
    assert set(_read(ws.quarantine)["_reject_reason"]) == {"missing_name", "invalid_url"}
    assert len(_read(ws.bronze)) == 8                              # bronze keeps everything as received


def test_quality_gate_blocks_dirty_batch_and_logs_it(tmp_path):
    ws = Workspace(tmp_path / "ws")
    dirty = PREAMBLE + HEADER + ",,https://x/in/a,,A,B,\n,,https://x/in/b,,A,B,\nOk,One,https://x/in/c,,A,B,\n"
    with pytest.raises(DataQualityError):
        ingest(_csv(tmp_path, dirty), ws)
    assert not _exists(ws.silver) and not _exists(ws.bronze)       # nothing loaded
    log = runs(ws)
    assert list(log["status"]) == ["failed_dq"] and "rejected" in log.iloc[0]["message"]


def test_missing_required_header_is_a_schema_error(tmp_path):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(SchemaError):
        ingest(_csv(tmp_path, "First Name,URL\nA,https://x/in/a\n"), ws)
    assert list(runs(ws)["status"]) == ["failed_schema"]


def test_idempotent_skip_and_force(tmp_path):
    ws = Workspace(tmp_path / "ws")
    p = _csv(tmp_path, MESSY)
    assert ingest(p, ws)["status"] == "loaded"
    assert ingest(p, ws)["status"] == "skipped_no_new_data"
    assert ingest(p, ws, force=True)["status"] == "loaded"
    assert len(_read(ws.silver)) == 5                              # re-load did not duplicate people


def test_incremental_merge_keeps_enrichment_and_reports_changes(tmp_path):
    ws = Workspace(tmp_path / "ws")
    enriched = ("First Name,Last Name,URL,Company,Position,Skills,Location,Notes\n"
                "Aarav,Sharma,https://x/in/aarav,Acme,Data Engineer,\"Snowflake, dbt\",Pune,Worked on Snowflake.\n"
                "Priya,Nair,https://x/in/priya,Globex,Data Analyst,\"SQL, Tableau\",Mumbai,\n"
                "Rohan,Iyer,https://x/in/rohan,Globex,Java Developer,Java,Pune,\n"
                "Meera,Rao,https://x/in/meera,Hooli,ML Engineer,PyTorch,Pune,\n")
    ingest(_csv(tmp_path, enriched, "a.csv"), ws)
    plain = ("First Name,Last Name,URL,Company,Position\n"                      # thinner, later export
             "Aarav,Sharma,https://x/in/aarav,Acme,Senior Data Engineer\n"      # promoted
             "Priya,Nair,https://x/in/priya,Globex,Data Analyst\n"              # unchanged
             "Kabir,Das,https://x/in/kabir,Hooli,DevOps Engineer\n"             # new
             "Isha,Jain,https://x/in/isha,Hooli,Frontend Engineer\n")           # new
    r = ingest(_csv(tmp_path, plain, "b.csv"), ws)
    assert (r["silver_inserted"], r["silver_updated"], r["silver_changed"], r["silver_total"]) == (2, 2, 1, 6)

    silver = _read(ws.silver).set_index("name")
    a = silver.loc["Aarav Sharma"]
    assert a["position"] == "Senior Data Engineer"                 # new fact wins
    assert a["location"] == "Pune" and "snowflake" in a["skills"] and "dbt" in a["skills"]   # enrichment kept
    assert a["first_seen_at"] <= a["updated_at"]
    assert list(runs(ws)["status"]) == ["loaded", "loaded"]


def test_load_workspace_roundtrip_for_search(tmp_path):
    ws = Workspace(tmp_path / "ws")
    ingest(_csv(tmp_path, MESSY), ws)
    silver, index = load_workspace(ws)
    assert list(silver["id"]) == index["ids"] and silver["seniority"].dtype == "float64"


def test_consecutive_batches_with_differently_shaped_rejects_can_both_land(tmp_path):
    """Regression: scattered rejects then a single reject used to give Arrow two different schemas."""
    ws = Workspace(tmp_path / "ws")
    good = [f"P{i},Q{i},https://x/in/p{i},,Acme,Data Engineer,01 Jan 2024" for i in range(20)]
    first = PREAMBLE + HEADER + "\n".join([good[0], ",,https://x/in/g1,,A,B,", good[1], good[2],
                                           "Bad,Url,nope,,A,B,", *good[3:]]) + "\n"
    ingest(_csv(tmp_path, first, "a.csv"), ws)
    second = PREAMBLE + HEADER + "\n".join([*good[10:], ",,https://x/in/g2,,A,B,"]) + "\n"
    ingest(_csv(tmp_path, second, "b.csv"), ws)
    assert len(_read(ws.quarantine)) == 3


def test_cli_exit_codes(tmp_path):
    import subprocess
    import sys
    bad = tmp_path / "bad.csv"
    bad.write_text(HEADER + ",,https://x/in/a,,A,B,\nOk,One,https://x/in/c,,A,B,\n")
    r = subprocess.run([sys.executable, "-m", "referral_copilot", "ingest", "--connections", str(bad),
                        "--workdir", str(tmp_path / "ws")], capture_output=True, text=True)
    assert r.returncode == 2 and "REFUSED" in r.stderr
