"""Évaluation quantitative du moteur de recommandation (Precision@K, Recall@K, NDCG@K, MRR)."""

from __future__ import annotations

import csv
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from rke.evaluation.io import read_jsonl, write_jsonl
from rke.recommender.hybrid import DEFAULT_HYBRID_WEIGHTS, HybridRecommender, normalize_scores


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def dcg_at_k(ranked_ids: Sequence[str], relevance_map: Mapping[str, float], k: int) -> float:
    score = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        rel = float(relevance_map.get(doc_id, 0.0))
        if rel > 0.0:
            score += ((2.0 ** rel) - 1.0) / math.log2(rank + 1.0)
    return score


def ndcg_at_k(ranked_ids: Sequence[str], relevance_map: Mapping[str, float], k: int) -> float:
    if k <= 0:
        return 0.0
    ideal_order = sorted(
        (doc_id for doc_id, rel in relevance_map.items() if rel > 0.0),
        key=lambda did: (-float(relevance_map[did]), did),
    )
    idcg = dcg_at_k(ideal_order, relevance_map, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance_map, k) / idcg


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _normalize_relevance(raw: Mapping[str, Any] | Sequence[str]) -> dict[str, float]:
    if isinstance(raw, Mapping):
        return {str(k): float(v) for k, v in raw.items() if float(v) > 0.0}
    return {str(doc_id): 1.0 for doc_id in raw}


def load_benchmark_queries(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    queries: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        relevant = _normalize_relevance(row.get("relevant") or {})
        if not relevant:
            continue
        queries.append(
            {
                "query_id": str(row.get("query_id") or f"q-{idx + 1}"),
                "doc_id": row.get("doc_id"),
                "query_text": row.get("query_text"),
                "split": row.get("split", "test"),
                "relevant": relevant,
            }
        )
    return queries


def _evaluate_single_mode(
    recommender: HybridRecommender,
    queries: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    ks: Sequence[int],
    weights: tuple[float, float, float],
    splits: Sequence[str] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    max_k = max(ks)
    per_query: list[dict[str, Any]] = []
    sums: dict[str, float] = {"mrr": 0.0}
    for k in ks:
        sums[f"precision@{k}"] = 0.0
        sums[f"recall@{k}"] = 0.0
        sums[f"ndcg@{k}"] = 0.0

    evaluated = 0
    for query in queries:
        relevance_map = _normalize_relevance(query["relevant"])
        relevant_ids = {did for did, rel in relevance_map.items() if rel > 0.0}
        if not relevant_ids:
            continue
        if query.get("doc_id"):
            recs = recommender.recommend_for_document(
                str(query["doc_id"]),
                top_k=max(max_k, len(recommender.docs)),
                mode=mode,
                weights=weights,
                splits=splits,
            )
        elif query.get("query_text"):
            recs = recommender.recommend_for_query(
                str(query["query_text"]),
                top_k=max(max_k, len(recommender.docs)),
                mode=mode,
                weights=weights,
                splits=splits,
            )
        else:
            raise ValueError(f"Requête invalide sans doc_id ni query_text : {query}")

        ranked_ids = [item["doc_id"] for item in recs]
        q_metrics: dict[str, Any] = {
            "query_id": query["query_id"],
            "mode": mode,
            "mrr": reciprocal_rank(ranked_ids, relevant_ids),
            "top_predictions": ranked_ids[:max_k],
        }
        sums["mrr"] += q_metrics["mrr"]
        for k in ks:
            p_k = precision_at_k(ranked_ids, relevant_ids, k)
            r_k = recall_at_k(ranked_ids, relevant_ids, k)
            n_k = ndcg_at_k(ranked_ids, relevance_map, k)
            q_metrics[f"precision@{k}"] = p_k
            q_metrics[f"recall@{k}"] = r_k
            q_metrics[f"ndcg@{k}"] = n_k
            sums[f"precision@{k}"] += p_k
            sums[f"recall@{k}"] += r_k
            sums[f"ndcg@{k}"] += n_k
        per_query.append(q_metrics)
        evaluated += 1

    if evaluated == 0:
        raise ValueError("Aucune requête évaluable avec au moins un document pertinent.")
    averages = {metric: round(total / evaluated, 6) for metric, total in sums.items()}
    averages["num_queries"] = evaluated
    return averages, per_query


@contextmanager
def _masked_citations(recommender: HybridRecommender, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    saved = {doc_id: set(doc.cited_openalex_ids) for doc_id, doc in recommender.docs.items()}
    try:
        for doc in recommender.docs.values():
            doc.cited_openalex_ids = set()
        recommender.graph.fit(list(recommender.docs.values()))
        yield
    finally:
        for doc_id, cids in saved.items():
            recommender.docs[doc_id].cited_openalex_ids = cids
        recommender.graph.fit(list(recommender.docs.values()))


def tune_hybrid_weights(
    recommender: HybridRecommender,
    dev_queries: Sequence[Mapping[str, Any]],
    *,
    metric_k: int = 10,
    step: float = 0.1,
    splits: Sequence[str] | None = None,
    mask_direct_citations: bool = False,
) -> dict[str, Any]:
    """Recherche par grille des poids (w_tfidf, w_specter2, w_graph) sur dev uniquement."""

    with _masked_citations(recommender, mask_direct_citations):
        precomputed: list[tuple[list[str], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]] = []
        for query in dev_queries:
            relevance_map = _normalize_relevance(query["relevant"])
            if not relevance_map:
                continue
            if query.get("doc_id"):
                doc_id = str(query["doc_id"])
                cands = recommender._filtered_candidate_ids(exclude_doc_id=doc_id, splits=splits)
                s_t = recommender.tfidf.score_document(doc_id)
                s_s = recommender.specter2.score_document(doc_id)
                s_g = recommender.graph.score_document(doc_id)
            else:
                q_text = str(query.get("query_text") or "")
                cands = recommender._filtered_candidate_ids(splits=splits)
                s_t = recommender.tfidf.score_query(q_text)
                s_s = recommender.specter2.score_query(q_text)
                s_g = recommender.graph.score_query(q_text)
            n_t = normalize_scores({cid: s_t.get(cid, 0.0) for cid in cands})
            n_s = normalize_scores({cid: s_s.get(cid, 0.0) for cid in cands})
            n_g = normalize_scores({cid: s_g.get(cid, 0.0) for cid in cands})
            precomputed.append((cands, n_t, n_s, n_g, relevance_map))

    if not precomputed:
        raise ValueError("Aucune requête dev évaluable pour l'optimisation des poids.")

    steps = round(1.0 / step)
    best_weights = DEFAULT_HYBRID_WEIGHTS
    best_ndcg = -1.0
    num_trials = 0

    for i in range(steps + 1):
        for j in range(steps - i + 1):
            k_idx = steps - i - j
            w_t, w_s, w_g = round(i * step, 4), round(j * step, 4), round(k_idx * step, 4)
            total_ndcg = 0.0
            for cands, n_t, n_s, n_g, rel_map in precomputed:
                ranked = sorted(
                    cands,
                    key=lambda cid: (-(w_t * n_t[cid] + w_s * n_s[cid] + w_g * n_g[cid]), cid),
                )
                total_ndcg += ndcg_at_k(ranked, rel_map, metric_k)
            avg_ndcg = round(total_ndcg / len(precomputed), 6)
            num_trials += 1
            if avg_ndcg > best_ndcg:
                best_ndcg = avg_ndcg
                best_weights = (w_t, w_s, w_g)

    return {
        "best_weights": list(best_weights),
        f"best_ndcg@{metric_k}": best_ndcg,
        "num_trials": num_trials,
    }


def evaluate_recommender(
    recommender: HybridRecommender,
    queries: Sequence[Mapping[str, Any]],
    *,
    ks: Sequence[int] = (5, 10),
    modes: Sequence[str] = ("tfidf", "specter2", "graph", "hybrid"),
    weights: tuple[float, float, float] | None = None,
    splits: Sequence[str] | None = None,
    out_dir: Path | None = None,
    mask_direct_citations: bool = False,
) -> dict[str, Any]:
    """Évalue et compare TF-IDF, SPECTER2, Graphe et Hybride sur un jeu de requêtes."""

    with _masked_citations(recommender, mask_direct_citations):
        chosen_weights = weights or recommender.weights
        results_by_mode: dict[str, dict[str, float]] = {}
        all_per_query: list[dict[str, Any]] = []
        for mode in modes:
            metrics, per_q = _evaluate_single_mode(
                recommender,
                queries,
                mode=mode,
                ks=ks,
                weights=chosen_weights,
                splits=splits,
            )
            results_by_mode[mode] = metrics
            all_per_query.extend(per_q)

    report = {
        "weights": {
            "tfidf": chosen_weights[0],
            "specter2": chosen_weights[1],
            "graph": chosen_weights[2],
        },
        "ks": list(ks),
        "mask_direct_citations": mask_direct_citations,
        "corpus_size": len(recommender.docs),
        "results": results_by_mode,
    }

    if out_dir is not None:
        _write_eval_artifacts(out_dir, report, all_per_query, ks)
    return report


def _write_eval_artifacts(
    out_dir: Path,
    report: Mapping[str, Any],
    per_query: Iterable[Mapping[str, Any]],
    ks: Sequence[int],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_jsonl(out_dir / "per_query.jsonl", per_query)

    columns = ["mode", "num_queries", "mrr"]
    for k in ks:
        columns.extend([f"precision@{k}", f"recall@{k}", f"ndcg@{k}"])
    with (out_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for mode, metrics in report["results"].items():
            writer.writerow({"mode": mode, **{col: metrics.get(col) for col in columns if col != "mode"}})

    lines = [
        "# Évaluation du système de recommandation",
        "",
        f"- Taille du corpus évalué : `{report['corpus_size']}` documents",
        f"- Poids hybrides `(tfidf, specter2, graph)` : `{report['weights']}`",
        f"- Masquage des citations directes : `{report['mask_direct_citations']}`",
        "",
        "| Modèle | Requêtes | MRR | " + " | ".join(f"P@{k} | R@{k} | NDCG@{k}" for k in ks) + " |",
        "|---|---:|---:|" + "|".join("---:|---:|---:" for _ in ks) + "|",
    ]
    for mode, metrics in report["results"].items():
        k_cells = " | ".join(
            f"{metrics[f'precision@{k}']:.4f} | {metrics[f'recall@{k}']:.4f} | {metrics[f'ndcg@{k}']:.4f}"
            for k in ks
        )
        lines.append(f"| {mode} | {metrics['num_queries']} | {metrics['mrr']:.4f} | {k_cells} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
