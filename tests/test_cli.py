from pathlib import Path

from referral_copilot import cli

ROOT = Path(__file__).resolve().parents[1]


def test_cli_free_text_answer_reaches_the_agent_and_approval_is_selective(tmp_path, monkeypatch, capsys):
    ws = str(tmp_path / "ws")
    cli.main(["ingest", "--connections", str(ROOT / "data/sample/connections_sample.csv"), "--workdir", ws])
    jd = tmp_path / "jd.txt"
    jd.write_text("Engineer\nWe need someone great.\n")
    answers = iter(["python, sql, dbt", "1"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    capsys.readouterr()
    cli.main(["match", "--jd", str(jd), "--workdir", ws, "--top-k", "2"])
    out = capsys.readouterr().out
    assert "required: python, sql, dbt" in out
    assert out.count("[approved]") == 1 and out.count("[not approved]") == 1
    assert "an Engineer" in out
