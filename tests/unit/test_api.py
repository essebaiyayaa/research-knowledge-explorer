from __future__ import annotations

from pathlib import Path

from rke.api.config import ApiSettings
from rke.api.ingest_service import create_ingest_job
from rke.api.state import AppState
from rke.cli import build_parser
from rke.graph.client import GraphClient
from rke.graph.config import Neo4jConfig


class _DummyDriver:
    def verify_connectivity(self) -> None:
        return None

    def session(self, database: str | None = None):
        raise AssertionError("not expected")

    def close(self) -> None:
        return None


def test_api_settings_and_job_state(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RKE_GROBID_URL", "http://grobid:8070")
    settings = ApiSettings.from_env(project_root=tmp_path)
    assert settings.grobid_url_override == "http://grobid:8070"

    state = AppState(
        settings=settings,
        graph_client=GraphClient(Neo4jConfig(), driver=_DummyDriver()),
    )
    job = create_ingest_job(state, "paper.pdf")
    assert job["status"] == "queued"
    assert state.get_job(job["job_id"])["filename"] == "paper.pdf"


def test_cli_serve_api_parser() -> None:
    args = build_parser().parse_args(["serve-api", "--host", "0.0.0.0", "--port", "9000"])
    assert args.command == "serve-api"
    assert args.host == "0.0.0.0"
    assert args.port == 9000
