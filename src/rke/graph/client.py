"""Client Neo4j mince encapsulant le driver officiel."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

from rke.graph.config import Neo4jConfig
from rke.graph.schema import ensure_schema


class GraphConnectionError(RuntimeError):
    """Erreur levée lorsque le driver ou la base Neo4j est indisponible."""


class GraphClient:
    """Gestionnaire de connexion Neo4j avec contexte et helpers de lecture/écriture."""

    def __init__(self, config: Neo4jConfig, *, driver: Any | None = None) -> None:
        self.config = config
        if driver is not None:
            self._driver = driver
        else:
            try:
                from neo4j import GraphDatabase
            except ImportError as error:
                raise GraphConnectionError(
                    "Le paquet 'neo4j' n'est pas installé. Installez requirements-app.txt."
                ) from error
            self._driver = GraphDatabase.driver(config.uri, auth=(config.user, config.password))

    def __enter__(self) -> "GraphClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._driver.close()

    def verify_connectivity(self) -> None:
        try:
            self._driver.verify_connectivity()
        except Exception as error:
            raise GraphConnectionError(
                f"Impossible de joindre Neo4j sur {self.config.uri} : {error}"
            ) from error

    @contextmanager
    def session(self) -> Iterator[Any]:
        session = self._driver.session(database=self.config.database)
        try:
            yield session
        finally:
            session.close()

    def ensure_schema(self) -> int:
        with self.session() as session:
            return ensure_schema(session)

    def execute_read(self, fn: Callable[[Any], Any]) -> Any:
        with self.session() as session:
            return session.execute_read(fn)

    def execute_write(self, fn: Callable[[Any], Any]) -> Any:
        with self.session() as session:
            return session.execute_write(fn)

    def get_stats(self) -> dict[str, Any]:
        """Retourne les effectifs de nœuds et de relations par étiquette/type."""

        def _query(tx: Any) -> dict[str, Any]:
            nodes = {
                row["label"]: int(row["total"])
                for row in tx.run(
                    "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS total ORDER BY label"
                )
            }
            rels = {
                row["type"]: int(row["total"])
                for row in tx.run(
                    "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS total ORDER BY type"
                )
            }
            return {"nodes": nodes, "relationships": rels}

        return self.execute_read(_query)
