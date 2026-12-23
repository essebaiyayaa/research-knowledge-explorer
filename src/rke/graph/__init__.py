"""Module graphe Neo4j : configuration, schéma, client et chargeur idempotent."""

from rke.graph.client import GraphClient, GraphConnectionError
from rke.graph.config import Neo4jConfig
from rke.graph.loader import (
    load_all_ingestion_packages,
    load_graph_directory,
    load_scierc_graph,
    verify_manifest,
)
from rke.graph.schema import SCHEMA_STATEMENTS, ensure_schema

__all__ = [
    "GraphClient",
    "GraphConnectionError",
    "Neo4jConfig",
    "SCHEMA_STATEMENTS",
    "ensure_schema",
    "load_all_ingestion_packages",
    "load_graph_directory",
    "load_scierc_graph",
    "verify_manifest",
]
