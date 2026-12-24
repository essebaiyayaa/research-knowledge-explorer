"""État partagé de l'application FastAPI (Neo4j, recommandation, prédicteurs, jobs)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from rke.api.config import ApiSettings
from rke.graph.client import GraphClient
from rke.ingestion.config import load_ingestion_config
from rke.ingestion.defaults import load_scierc_baselines
from rke.recommender.corpus import load_corpus_from_neo4j
from rke.recommender.hybrid import HybridRecommender


class AppState:
    """Conteneur centralisé des ressources partagées du serveur API."""

    def __init__(
        self,
        settings: ApiSettings | None = None,
        *,
        graph_client: GraphClient | None = None,
        recommender: HybridRecommender | None = None,
        ner_predictor: Any = None,
        relation_predictor: Any = None,
        predictor_mode: str | None = None,
    ) -> None:
        self.settings = settings or ApiSettings.from_env()
        self.graph_client = graph_client or GraphClient(self.settings.neo4j)
        self.recommender = recommender
        self.ner_predictor = ner_predictor
        self.relation_predictor = relation_predictor
        self._predictor_mode = predictor_mode
        self._lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}

    def ingestion_config(self) -> dict[str, Any]:
        cfg = load_ingestion_config(self.settings.project_root / "configs" / "ingestion.yaml")
        if self.settings.grobid_url_override:
            cfg["grobid_url"] = self.settings.grobid_url_override
        return cfg

    @property
    def predictor_mode(self) -> str:
        if self._predictor_mode:
            return self._predictor_mode
        if (self.settings.dl_model_dir / "run_card.json").is_file():
            return f"scibert:{self.settings.dl_model_dir.name}"
        return "baselines:crf+lr"

    def ensure_predictors(self) -> tuple[Any, Any, str]:
        with self._lock:
            if self.ner_predictor is not None and self.relation_predictor is not None:
                return self.ner_predictor, self.relation_predictor, self.predictor_mode
            if (self.settings.dl_model_dir / "run_card.json").is_file():
                from rke.inference.bert_predictors import BertNerPredictor, BertRelationPredictor

                self.ner_predictor = BertNerPredictor(model_path=self.settings.dl_model_dir, device="auto")
                self.relation_predictor = BertRelationPredictor(model_path=self.settings.dl_model_dir, device="auto")
                self._predictor_mode = f"scibert:{self.settings.dl_model_dir.name}"
            else:
                self.ner_predictor, self.relation_predictor = load_scierc_baselines(self.settings.project_root)
                self._predictor_mode = "baselines:crf+lr"
            return self.ner_predictor, self.relation_predictor, self.predictor_mode

    def get_recommender(self) -> HybridRecommender | None:
        with self._lock:
            if self.recommender is not None:
                return self.recommender
            index_dir = self.settings.recommender_index_dir
            if (index_dir / "hybrid_config.json").is_file():
                self.recommender = HybridRecommender.load(index_dir, device="auto")
                return self.recommender
            return None

    def refresh_recommender_from_neo4j(self) -> HybridRecommender | None:
        docs = load_corpus_from_neo4j(self.graph_client)
        if not docs:
            return None
        index_dir: Path = self.settings.recommender_index_dir
        with self._lock:
            rec = HybridRecommender()
            rec.fit(docs, cache_dir=index_dir)
            rec.save(index_dir)
            self.recommender = rec
            return self.recommender

    def set_job(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self.jobs[job_id] = dict(payload)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return dict(job) if job is not None else None

    def close(self) -> None:
        self.graph_client.close()
