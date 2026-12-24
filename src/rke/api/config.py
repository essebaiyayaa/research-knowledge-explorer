"""Configuration de l'API FastAPI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from rke.graph.config import Neo4jConfig


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ApiSettings:
    """Paramètres runtime du backend FastAPI."""

    project_root: Path
    neo4j: Neo4jConfig
    recommender_index_dir: Path
    dl_model_dir: Path
    upload_dir: Path
    grobid_url_override: str | None
    cors_origins: tuple[str, ...]
    eager_load_models: bool = False

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "ApiSettings":
        root = Path(os.getenv("RKE_PROJECT_ROOT") or project_root or _default_project_root()).resolve()
        env_path = root / ".env"
        if env_path.is_file():
            load_dotenv(env_path)
        else:
            load_dotenv()

        index_raw = os.getenv("RKE_RECOMMENDER_INDEX") or "artifacts/recommender/default"
        index_dir = Path(index_raw)
        if not index_dir.is_absolute():
            index_dir = root / index_dir

        model_raw = os.getenv("RKE_DL_MODEL_DIR") or "artifacts/models/dl/scierc/scibert-mlp_seed42"
        model_dir = Path(model_raw)
        if not model_dir.is_absolute():
            model_dir = root / model_dir

        upload_raw = os.getenv("RKE_UPLOAD_DIR") or "data/pdfs_local/uploads"
        upload_dir = Path(upload_raw)
        if not upload_dir.is_absolute():
            upload_dir = root / upload_dir

        cors_raw = os.getenv(
            "RKE_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080",
        )
        cors = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip())

        return cls(
            project_root=root,
            neo4j=Neo4jConfig.from_env(env_path),
            recommender_index_dir=index_dir,
            dl_model_dir=model_dir,
            upload_dir=upload_dir,
            grobid_url_override=(os.getenv("RKE_GROBID_URL") or os.getenv("GROBID_URL") or "").strip() or None,
            cors_origins=cors,
            eager_load_models=os.getenv("RKE_EAGER_LOAD_MODELS", "").strip().lower() in {"1", "true", "yes"},
        )
