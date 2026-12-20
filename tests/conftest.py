from pathlib import Path

import pytest

from referral_copilot.graph import Context
from referral_copilot.ingest import Workspace, ingest, load_workspace

ROOT = Path(__file__).resolve().parents[1]
JD = (ROOT / "data/sample/jds/data_engineer_senior.txt").read_text()


@pytest.fixture(scope="session")
def ctx(tmp_path_factory):
    ws = Workspace(tmp_path_factory.mktemp("ws"))
    ingest(ROOT / "data/sample/connections_sample.csv", ws)
    silver, index = load_workspace(ws)
    return Context(silver=silver, index=index, llm=None, github=None)
