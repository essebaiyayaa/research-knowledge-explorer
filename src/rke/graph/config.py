"""Configuration de connexion Neo4j pour le graphe de connaissances."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_PASSWORD = "rke_password_123"
DEFAULT_NEO4J_DATABASE = "neo4j"


@dataclass(frozen=True)
class Neo4jConfig:
    """Paramètres de connexion au serveur Neo4j."""

    uri: str = DEFAULT_NEO4J_URI
    user: str = DEFAULT_NEO4J_USER
    password: str = DEFAULT_NEO4J_PASSWORD
    database: str = DEFAULT_NEO4J_DATABASE

    @classmethod
    def from_env(
        cls,
        env_path: Path | None = None,
        *,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ) -> "Neo4jConfig":
        """Charge la configuration depuis `.env` et les variables d'environnement."""

        if env_path is not None and env_path.is_file():
            load_dotenv(env_path)
        else:
            load_dotenv()
        return cls(
            uri=(uri or os.getenv("NEO4J_URI") or DEFAULT_NEO4J_URI).strip(),
            user=(user or os.getenv("NEO4J_USER") or DEFAULT_NEO4J_USER).strip(),
            password=(password or os.getenv("NEO4J_PASSWORD") or DEFAULT_NEO4J_PASSWORD).strip(),
            database=(database or os.getenv("NEO4J_DATABASE") or DEFAULT_NEO4J_DATABASE).strip(),
        )
