"""Commandes de référence du projet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_path(path: Path) -> Path:
    """Résout un chemin relatif depuis la racine, quel que soit le dossier courant."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_config(path: Path) -> dict[str, str]:
    with _project_path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_demo_outputs(config_path: Path, output_dir: Path | None) -> int:
    config = _read_config(config_path)
    fixture_dir = _project_path(Path(config["fixture_dir"]))
    target = _project_path(output_dir or Path(config["output_dir"]))
    target.mkdir(parents=True, exist_ok=True)

    entity_path = fixture_dir / "minimal_entities.jsonl"
    first_entity = json.loads(entity_path.read_text(encoding="utf-8").splitlines()[0])
    prediction = {
        **first_entity,
        "is_gold": False,
        "score": 1.0,
        "model_name": "demo",
        "model_version": "0.1.0",
    }
    (target / "predictions.jsonl").write_text(
        json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (target / "metrics.json").write_text("{}\n", encoding="utf-8")
    (target / "per_label.csv").write_text("label,precision,recall,f1,support\n", encoding="utf-8")
    (target / "confusion.csv").write_text("gold,predicted,count\n", encoding="utf-8")
    (target / "errors.jsonl").write_text("", encoding="utf-8")
    (target / "summary.md").write_text(
        "# Rapport de démonstration\n\nAucune métrique n'est calculée dans cette démonstration.\n",
        encoding="utf-8",
    )
    return 0


def _audit_data(corpus: str) -> int:
    if corpus == "scier":
        from rke.data.audit import audit_scier_directory

        report = audit_scier_directory(_scier_plm_directory())
    elif corpus == "scierc":
        from rke.data.audit import audit_scierc_directory

        report = audit_scierc_directory(PROJECT_ROOT / "data" / "raw" / "scierc" / "processed_data" / "json")
    else:
        raise SystemExit(f"Corpus non pris en charge : {corpus}")
    output = PROJECT_ROOT / "artifacts" / f"data_audit_{corpus}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.relative_to(PROJECT_ROOT))
    return 0


def _scier_plm_directory() -> Path:
    candidates = list((PROJECT_ROOT / "data" / "raw" / "scier").glob("SciER-*/SciER/PLM"))
    if len(candidates) != 1:
        raise SystemExit("Le dossier PLM SciER brut est introuvable ou ambigu.")
    return candidates[0]


def _prepare_scier_canonical() -> int:
    from rke.data.adapters import prepare_scier_canonical

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scier_canonical(
        _scier_plm_directory(),
        PROJECT_ROOT / "data" / "interim" / "scier",
        int(config["seed"]),
    )
    audit_path = PROJECT_ROOT / "artifacts" / "data_audit_scier.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["canonical_preparation"] = result
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(audit_path.relative_to(PROJECT_ROOT))
    return 0


def _prepare_scier_ner() -> int:
    from rke.data.ner import prepare_scier_ner

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scier_ner(
        PROJECT_ROOT / "data" / "interim" / "scier",
        PROJECT_ROOT / "data" / "processed" / "scier" / "v1" / "ner",
        PROJECT_ROOT,
        int(config["seed"]),
    )
    print(json.dumps(result["manifest"]["verification"], ensure_ascii=False))
    return 0


def _prepare_scier_relations() -> int:
    from rke.data.relations import prepare_scier_relations

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scier_relations(
        PROJECT_ROOT / "data" / "interim" / "scier",
        PROJECT_ROOT / "data" / "processed" / "scier" / "v1" / "ner",
        PROJECT_ROOT / "data" / "processed" / "scier" / "v1" / "relations",
        PROJECT_ROOT,
        int(config["seed"]),
    )
    print(json.dumps(result["manifest"]["verification"], ensure_ascii=False))
    return 0


def _prepare_scierc_canonical() -> int:
    from rke.data.adapters import prepare_scierc_canonical

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scierc_canonical(
        PROJECT_ROOT / "data" / "raw" / "scierc" / "processed_data" / "json",
        PROJECT_ROOT / "data" / "interim" / "scierc",
        int(config["seed"]),
    )
    audit_path = PROJECT_ROOT / "artifacts" / "data_audit_scierc.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["canonical_preparation"] = result
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(audit_path.relative_to(PROJECT_ROOT))
    return 0


def _prepare_scierc_ner() -> int:
    from rke.data.ner import prepare_scierc_ner

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scierc_ner(
        PROJECT_ROOT / "data" / "interim" / "scierc",
        PROJECT_ROOT / "data" / "processed" / "scierc" / "v1" / "ner",
        PROJECT_ROOT,
        int(config["seed"]),
    )
    print(json.dumps(result["manifest"]["verification"], ensure_ascii=False))
    return 0


def _prepare_scierc_relations() -> int:
    from rke.data.relations import prepare_scierc_relations

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scierc_relations(
        PROJECT_ROOT / "data" / "interim" / "scierc",
        PROJECT_ROOT / "data" / "processed" / "scierc" / "v1" / "ner",
        PROJECT_ROOT / "data" / "processed" / "scierc" / "v1" / "relations",
        PROJECT_ROOT,
        int(config["seed"]),
    )
    print(json.dumps(result["manifest"]["verification"], ensure_ascii=False))
    return 0


def _prepare_scierc_graph() -> int:
    from rke.data.graph import prepare_scierc_graph

    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = prepare_scierc_graph(
        PROJECT_ROOT / "data" / "interim" / "scierc",
        PROJECT_ROOT / "data" / "processed" / "scierc" / "v1" / "graph",
        PROJECT_ROOT,
        int(config["seed"]),
    )
    print(json.dumps(result["verification"], ensure_ascii=False))
    return 0


def _train_baseline(kind: str, corpus: str) -> int:
    from rke.baselines.train import train_crf, train_re
    config = _read_config(PROJECT_ROOT / "configs" / "models" / "baselines.json")
    result = train_crf(PROJECT_ROOT, config, corpus) if kind == "crf" else train_re(PROJECT_ROOT, config, corpus)
    print(json.dumps({"best": result["best"], "artifact": str(result["artifact"].relative_to(PROJECT_ROOT))}, ensure_ascii=False))
    return 0


def _ingest_pdf(args: argparse.Namespace) -> int:
    from rke.inference.loading import (
        PredictorLoadError,
        load_ner_predictor,
        load_relation_predictor,
        parse_predictor_args,
    )
    from rke.inference.validation import PredictorOutputError
    from rke.ingestion.config import load_ingestion_config
    from rke.ingestion.pipeline import ingest_pdf

    config = load_ingestion_config(PROJECT_ROOT / "configs" / "ingestion.yaml")
    if args.section_mode:
        config["section_mode"] = args.section_mode
    pdfs: list[Path]
    if args.pdf is not None:
        pdfs = [_project_path(args.pdf)]
    else:
        directory = _project_path(args.pdf_dir)
        pdfs = sorted(directory.glob("*.pdf")) if directory.is_dir() else []
    if not pdfs:
        raise SystemExit("Aucun PDF à ingérer.")
    from rke.ingestion.enrich import enrich_document, write_resolution_sample
    from rke.ingestion.openalex import MissingOpenAlexKey, build_openalex_client

    try:
        predictor_args = parse_predictor_args(
            list(args.predictor_arg or []) or config.get("predictor_args")
        )
        ner_path = args.ner_predictor or config.get("ner_predictor")
        relation_path = args.relation_predictor or config.get("relation_predictor")
        ner_predictor = (
            load_ner_predictor(str(ner_path), predictor_args, project=PROJECT_ROOT) if ner_path else None
        )
        relation_predictor = (
            load_relation_predictor(str(relation_path), predictor_args, project=PROJECT_ROOT)
            if relation_path
            else None
        )
    except PredictorLoadError as error:
        raise SystemExit(str(error)) from error

    output_dir = _project_path(args.output_dir) if args.output_dir is not None else None
    interim_root = (output_dir / "interim") if output_dir is not None else None
    package_root = (output_dir / "packages") if output_dir is not None else None
    cache_root = (PROJECT_ROOT / "data" / "interim" / "ingestion") if output_dir is not None else None

    try:
        openalex_client = build_openalex_client(PROJECT_ROOT, config, no_openalex=args.no_openalex)
    except MissingOpenAlexKey as error:
        raise SystemExit(str(error)) from error
    reports = []
    for pdf in pdfs:
        try:
            result = ingest_pdf(
                PROJECT_ROOT,
                pdf,
                config,
                ner=ner_predictor,
                relations=relation_predictor,
                run_models=not args.skip_models,
                openalex_client=openalex_client,
                no_openalex=args.no_openalex,
                interim_root=interim_root,
                cache_root=cache_root,
            )
        except PredictorOutputError as error:
            raise SystemExit(str(error)) from error
        if result["state"]["state"] == "parsed":
            enriched = enrich_document(
                PROJECT_ROOT,
                result,
                config,
                openalex_client=openalex_client,
                no_openalex=args.no_openalex,
                interim_root=interim_root,
                package_root=package_root,
            )
            result["document"] = enriched["document"]
            result["enrichment"] = enriched
        parsed = result.get("parsed") or {}
        reports.append(
            {
                "pdf": str(pdf),
                "state": result["state"]["state"],
                "title": result["document"].get("title"),
                "doi": result["document"].get("doi"),
                "authors": [author["name"] for author in result["document"].get("authors") or []],
                "n_sections": len(parsed.get("sections") or []),
                "n_sentences": len(result["sentences"]),
                "n_references": len(parsed.get("references") or result["document"].get("citations") or []),
                "openalex_id": result["document"].get("openalex_id"),
                "match_method": result["document"].get("match_method"),
                "tei_path": (result.get("provenance") or {}).get("tei_path"),
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
    if pdfs and output_dir is None:
        write_resolution_sample(PROJECT_ROOT, config)
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0


def _load_graph(args: argparse.Namespace) -> int:
    from rke.graph.client import GraphClient, GraphConnectionError
    from rke.graph.config import Neo4jConfig
    from rke.graph.loader import (
        load_all_ingestion_packages,
        load_graph_directory,
        load_scierc_graph,
    )

    if not args.scierc and not args.ingestion and not args.package_dir and not args.init_schema and not args.stats:
        raise SystemExit(
            "Spécifiez au moins une source (--scierc, --ingestion, --package-dir) ou --init-schema / --stats."
        )

    config = Neo4jConfig.from_env(
        PROJECT_ROOT / ".env",
        uri=args.uri,
        user=args.user,
        password=args.password,
        database=args.database,
    )
    results: dict[str, Any] = {}
    try:
        with GraphClient(config) as client:
            client.verify_connectivity()
            if args.init_schema and not (args.scierc or args.ingestion or args.package_dir):
                results["schema_statements"] = client.ensure_schema()
            common_kwargs = {
                "verify_manifest_flag": not args.skip_manifest_check,
                "validate_schemas": not args.skip_schema_validation,
                "ensure_schema_flag": not args.skip_schema,
                "resolve_missing_concepts": args.resolve_missing_concepts,
                "replace_existing": args.replace,
                "batch_size": args.batch_size,
            }
            if args.scierc:
                results["scierc"] = load_scierc_graph(client, PROJECT_ROOT, **common_kwargs)
            if args.ingestion:
                results["ingestion"] = load_all_ingestion_packages(client, PROJECT_ROOT, **common_kwargs)
            if args.package_dir:
                results["packages"] = [
                    load_graph_directory(client, _project_path(path), PROJECT_ROOT, **common_kwargs)
                    for path in args.package_dir
                ]
            if args.stats:
                results["stats"] = client.get_stats()
    except (GraphConnectionError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _parse_weights(raw: str | None) -> tuple[float, float, float] | None:
    if not raw:
        return None
    parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        raise SystemExit("--weights doit contenir 3 nombres séparés par des virgules (tfidf,specter2,graph).")
    return (parts[0], parts[1], parts[2])


def _build_recommender(args: argparse.Namespace) -> int:
    from rke.graph.client import GraphClient, GraphConnectionError
    from rke.graph.config import Neo4jConfig
    from rke.recommender.corpus import load_corpus_from_directories, load_corpus_from_neo4j
    from rke.recommender.hybrid import DEFAULT_HYBRID_WEIGHTS, HybridRecommender
    from rke.recommender.specter2 import Specter2Recommender

    if args.source == "neo4j":
        config = Neo4jConfig.from_env(
            PROJECT_ROOT / ".env",
            uri=args.uri,
            user=args.user,
            password=args.password,
            database=args.database,
        )
        try:
            with GraphClient(config) as client:
                client.verify_connectivity()
                documents = load_corpus_from_neo4j(client)
        except GraphConnectionError as error:
            raise SystemExit(str(error)) from error
    else:
        documents = load_corpus_from_directories(
            PROJECT_ROOT,
            include_scierc=not args.no_scierc,
            include_ingestion=not args.no_ingestion,
            package_dirs=list(args.package_dir or []),
        )
    if not documents:
        raise SystemExit("Aucun document trouvé pour construire l'index de recommandation.")
    out_dir = _project_path(args.out)
    weights = _parse_weights(args.weights) or DEFAULT_HYBRID_WEIGHTS
    specter2 = Specter2Recommender(model_name=args.model, device=args.device, batch_size=args.batch_size)
    recommender = HybridRecommender(specter2=specter2, weights=weights)
    recommender.fit(documents, cache_dir=out_dir)
    recommender.save(out_dir)
    print(
        json.dumps(
            {
                "source": args.source,
                "documents": len(documents),
                "model": args.model,
                "weights": list(weights),
                "index_dir": str(out_dir.relative_to(PROJECT_ROOT)) if out_dir.is_relative_to(PROJECT_ROOT) else str(out_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _recommend(args: argparse.Namespace) -> int:
    from rke.recommender.hybrid import HybridRecommender

    if not args.doc_id and not args.query:
        raise SystemExit("Spécifiez --doc-id ou --query.")
    index_dir = _project_path(args.index)
    recommender = HybridRecommender.load(index_dir, device=args.device)
    weights = _parse_weights(args.weights)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else None
    if args.doc_id:
        results = recommender.recommend_for_document(
            args.doc_id,
            top_k=args.k,
            mode=args.mode,
            weights=weights,
            splits=splits,
            only_with_title=args.only_with_title,
        )
    else:
        results = recommender.recommend_for_query(
            args.query,
            top_k=args.k,
            mode=args.mode,
            weights=weights,
            splits=splits,
            only_with_title=args.only_with_title,
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _build_rec_benchmark(args: argparse.Namespace) -> int:
    from rke.inference.loading import (
        PredictorLoadError,
        load_ner_predictor,
        load_relation_predictor,
        parse_predictor_args,
    )
    from rke.ingestion.config import load_ingestion_config
    from rke.ingestion.defaults import load_scierc_baselines
    from rke.recommender.benchmark import (
        build_citation_benchmark_queries,
        fetch_openalex_neighborhood_docs,
        save_benchmark_bundle,
    )

    ingestion_root = PROJECT_ROOT / "data" / "processed" / "ingestion" / "v1"
    seed_dirs = [
        *[p for p in sorted(ingestion_root.iterdir()) if p.is_dir() and (p / "documents.jsonl").is_file()],
        *[_project_path(p) for p in (args.package_dir or [])],
    ]
    if not seed_dirs:
        raise SystemExit("Aucun paquet PDF de départ trouvé pour construire le benchmark OpenAlex.")

    cfg = load_ingestion_config(PROJECT_ROOT / "configs" / "ingestion.yaml")
    ner_path = args.ner_predictor or cfg.get("ner_predictor")
    rel_path = args.relation_predictor or cfg.get("relation_predictor")
    try:
        pred_args = parse_predictor_args(list(args.predictor_arg or []) or cfg.get("predictor_args"))
        if ner_path and rel_path:
            ner_pred = load_ner_predictor(str(ner_path), pred_args, project=PROJECT_ROOT)
            rel_pred = load_relation_predictor(str(rel_path), pred_args, project=PROJECT_ROOT)
        else:
            ner_pred, rel_pred = load_scierc_baselines(PROJECT_ROOT)
    except PredictorLoadError as error:
        raise SystemExit(str(error)) from error

    docs = fetch_openalex_neighborhood_docs(
        PROJECT_ROOT,
        seed_dirs,
        max_works=args.max_works,
        ner_predictor=ner_pred,
        relation_predictor=rel_pred,
    )
    queries = build_citation_benchmark_queries(docs, min_relevant=args.min_relevant)
    out_dir = _project_path(args.out)
    docs_path, queries_path = save_benchmark_bundle(out_dir, docs, queries)
    print(
        json.dumps(
            {
                "documents": len(docs),
                "queries": len(queries),
                "docs_file": str(docs_path),
                "queries_file": str(queries_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _evaluate_recommender(args: argparse.Namespace) -> int:
    from rke.recommender.benchmark import load_benchmark_documents
    from rke.recommender.evaluate import (
        evaluate_recommender,
        load_benchmark_queries,
        tune_hybrid_weights,
    )
    from rke.recommender.hybrid import DEFAULT_HYBRID_WEIGHTS, HybridRecommender
    from rke.recommender.specter2 import Specter2Recommender

    queries = load_benchmark_queries(_project_path(args.benchmark))
    if not queries:
        raise SystemExit("Aucune requête valide dans le fichier benchmark.")
    out_dir = _project_path(args.out)
    if args.docs is not None:
        docs = load_benchmark_documents(_project_path(args.docs))
        specter2 = Specter2Recommender(model_name=args.model, device=args.device, batch_size=args.batch_size)
        recommender = HybridRecommender(specter2=specter2).fit(docs, cache_dir=out_dir / "cache")
    else:
        recommender = HybridRecommender.load(_project_path(args.index), device=args.device)

    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    weights = _parse_weights(args.weights) or DEFAULT_HYBRID_WEIGHTS
    tuning_info: dict[str, Any] | None = None
    eval_queries = queries
    if args.tune_weights:
        dev_queries = [q for q in queries if q.get("split") == "dev"]
        test_queries = [q for q in queries if q.get("split") == "test"]
        if dev_queries and test_queries:
            tuning_info = tune_hybrid_weights(
                recommender,
                dev_queries,
                metric_k=max(ks),
                mask_direct_citations=not args.no_mask_citations,
            )
            weights = tuple(tuning_info["best_weights"])  # type: ignore[assignment]
            eval_queries = test_queries
        else:
            tuning_info = tune_hybrid_weights(
                recommender,
                queries,
                metric_k=max(ks),
                mask_direct_citations=not args.no_mask_citations,
            )
            weights = tuple(tuning_info["best_weights"])  # type: ignore[assignment]

    report = evaluate_recommender(
        recommender,
        eval_queries,
        ks=ks,
        weights=weights,
        out_dir=out_dir,
        mask_direct_citations=not args.no_mask_citations,
    )
    if tuning_info is not None:
        report["tuning"] = tuning_info
        (out_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _serve_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rke.api.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _freeze_scier() -> int:
    from rke.baselines.freeze import write_scier_freeze

    payload = write_scier_freeze(PROJECT_ROOT)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _predict_baselines(corpus: str, split: str, allow_reread: bool) -> int:
    from rke.baselines.train import predict_scier_split, predict_split

    if corpus == "scier":
        written = predict_scier_split(PROJECT_ROOT, split, allow_reread=allow_reread)
    elif corpus == "scierc":
        written = predict_split(PROJECT_ROOT, split)
    else:
        raise SystemExit(f"Corpus non pris en charge : {corpus}")
    print(json.dumps(written, ensure_ascii=False, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from rke.evaluation.io import read_jsonl
    from rke.evaluation.ner import evaluate_ner_records
    from rke.evaluation.relations import evaluate_re_gold_pairs, evaluate_re_pipeline
    from rke.evaluation.reporting import write_report

    if args.demo:
        return _write_demo_outputs(args.config, args.output_dir)
    if args.task is None or args.gold is None or args.out is None:
        raise SystemExit("Utiliser evaluate ner|re avec --gold et --out, ou --demo.")
    gold_path = _project_path(args.gold)
    gold_rows = read_jsonl(gold_path)
    if not gold_rows:
        raise SystemExit("Le fichier gold est vide : corpus et split ne peuvent pas être déduits.")
    first_id = gold_rows[0].get("example_id") or gold_rows[0].get("pair_id")
    parts = str(first_id).split("/", 3)
    corpus, split = parts[0], parts[1]
    inputs = [gold_path]
    command = f"python -m rke.cli evaluate {args.task} --gold {args.gold} --out {args.out}"
    models: set[str] = set()
    if args.task == "ner":
        if args.pred is None:
            raise SystemExit("NER requiert --pred.")
        prediction_path = _project_path(args.pred)
        command += f" --pred {args.pred} --truth {args.truth}"
        predictions = read_jsonl(prediction_path)
        models = {f"{row.get('model_name')}@{row.get('model_version')}" for row in predictions if row.get("model_name") and row.get("model_version")}
        inputs.append(prediction_path)
        if args.truth == "full":
            flat_entity_count = sum(len(row["entities"]) for row in gold_rows)
            full_path = _project_path(args.full_entities or Path("data") / "interim" / corpus / split / "entities.jsonl")
            full_entities = read_jsonl(full_path)
            inputs.append(full_path)
            entities_by_sentence: dict[tuple[str, str], list[dict[str, object]]] = {}
            for entity in full_entities:
                entities_by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
            gold_rows = [
                {**row, "entities": entities_by_sentence.get((row["doc_id"], row["sentence_id"]), [])}
                for row in gold_rows
            ]
        metrics, errors, extra = evaluate_ner_records(gold_rows, predictions, args.min_score)
        if args.truth == "full":
            full_count = sum(len(row["entities"]) for row in gold_rows)
            metrics["full_truth_recall_ceiling"] = flat_entity_count / full_count if full_count else 0.0
    elif args.mode == "gold":
        if args.pred is None:
            raise SystemExit("RE sur entités gold requiert --pred.")
        prediction_path = _project_path(args.pred)
        command += f" --mode gold --pred {args.pred}"
        predictions = read_jsonl(prediction_path)
        models = {f"{row.get('model_name')}@{row.get('model_version')}" for row in predictions if row.get("model_name") and row.get("model_version")}
        metrics, errors, extra = evaluate_re_gold_pairs(gold_rows, predictions, args.min_score)
        inputs.append(prediction_path)
    else:
        if args.pred_entities is None or args.pred_relations is None:
            raise SystemExit("RE pipeline requiert --pred-entities et --pred-relations.")
        entities_path, relations_path = _project_path(args.pred_entities), _project_path(args.pred_relations)
        command += f" --mode pipeline --pred-entities {args.pred_entities} --pred-relations {args.pred_relations}"
        predicted_entities, predicted_relations = read_jsonl(entities_path), read_jsonl(relations_path)
        models = {f"{row.get('model_name')}@{row.get('model_version')}" for row in [*predicted_entities, *predicted_relations] if row.get("model_name") and row.get("model_version")}
        metrics, errors, extra = evaluate_re_pipeline(gold_rows, predicted_entities, predicted_relations, args.min_score)
        inputs.extend((entities_path, relations_path))
        if args.gold_predictions is not None:
            comparison, _, _ = evaluate_re_gold_pairs(gold_rows, read_jsonl(_project_path(args.gold_predictions)), args.min_score)
            metrics["comparison_to_gold_entities"] = {
                "strict_f1_gap": comparison["strict"]["f1"] - metrics["strict"]["f1"],
                "bounds_only_f1_gap": comparison["bounds_only"]["f1"] - metrics["bounds_only"]["f1"],
            }
            inputs.append(_project_path(args.gold_predictions))
    write_report(
        _project_path(args.out), metrics, errors,
        {"project_root": PROJECT_ROOT, "corpus": corpus, "split": split, "truth": args.truth, "min_score": args.min_score, "command": command, "models": sorted(models), **extra}, inputs,
    )
    print(_project_path(args.out).relative_to(PROJECT_ROOT))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rke.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_scierc = subparsers.add_parser("prepare-scierc")
    prepare_scierc.add_argument("--stage", choices=("canonical", "ner", "relations", "graph"), required=True)
    prepare_scier = subparsers.add_parser("prepare-scier")
    prepare_scier.add_argument("--stage", choices=("canonical", "ner", "relations"))
    train_crf = subparsers.add_parser("train-crf")
    train_crf.add_argument("--corpus", choices=("scierc", "scier"), default="scierc")
    train_re = subparsers.add_parser("train-re")
    train_re.add_argument("--corpus", choices=("scierc", "scier"), default="scierc")
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--corpus", choices=("scier",), required=True)
    predict = subparsers.add_parser("predict-baselines")
    predict.add_argument("--corpus", choices=("scierc", "scier"), required=True)
    predict.add_argument("--split", required=True)
    predict.add_argument("--allow-reread", action="store_true")
    ingest = subparsers.add_parser("ingest-pdf")
    ingest.add_argument("--pdf", type=Path)
    ingest.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs_local"))
    ingest.add_argument("--section-mode", choices=("abstract_only", "key_sections", "full_text"))
    ingest.add_argument("--skip-models", action="store_true")
    ingest.add_argument("--no-openalex", action="store_true")
    ingest.add_argument("--ner-predictor")
    ingest.add_argument("--relation-predictor")
    ingest.add_argument("--predictor-arg", action="append", default=[])
    ingest.add_argument("--output-dir", type=Path)
    audit = subparsers.add_parser("audit-data")
    audit.add_argument("--corpus", choices=("scier", "scierc"), required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("task", choices=("ner", "re"), nargs="?")
    evaluate.add_argument("--demo", action="store_true")
    evaluate.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument("--gold", type=Path)
    evaluate.add_argument("--pred", type=Path)
    evaluate.add_argument("--pred-entities", type=Path)
    evaluate.add_argument("--pred-relations", type=Path)
    evaluate.add_argument("--gold-predictions", type=Path)
    evaluate.add_argument("--out", type=Path)
    evaluate.add_argument("--truth", choices=("flat", "full"), default="flat")
    evaluate.add_argument("--full-entities", type=Path)
    evaluate.add_argument("--mode", choices=("gold", "pipeline"), default="gold")
    evaluate.add_argument("--min-score", type=float)
    load_graph = subparsers.add_parser("load-graph")
    load_graph.add_argument("--scierc", action="store_true")
    load_graph.add_argument("--ingestion", action="store_true")
    load_graph.add_argument("--package-dir", type=Path, action="append", default=[])
    load_graph.add_argument("--init-schema", action="store_true")
    load_graph.add_argument("--skip-schema", action="store_true")
    load_graph.add_argument("--skip-manifest-check", action="store_true")
    load_graph.add_argument("--skip-schema-validation", action="store_true")
    load_graph.add_argument("--resolve-missing-concepts", action="store_true")
    load_graph.add_argument("--replace", action="store_true")
    load_graph.add_argument("--stats", action="store_true")
    load_graph.add_argument("--batch-size", type=int, default=500)
    load_graph.add_argument("--uri")
    load_graph.add_argument("--user")
    load_graph.add_argument("--password")
    load_graph.add_argument("--database")

    build_rec = subparsers.add_parser("build-recommender")
    build_rec.add_argument("--source", choices=("files", "neo4j"), default="files")
    build_rec.add_argument("--out", type=Path, default=Path("artifacts/recommender/default"))
    build_rec.add_argument("--model", default="allenai/specter2_base")
    build_rec.add_argument("--device", default="auto")
    build_rec.add_argument("--batch-size", type=int, default=16)
    build_rec.add_argument("--weights")
    build_rec.add_argument("--no-scierc", action="store_true")
    build_rec.add_argument("--no-ingestion", action="store_true")
    build_rec.add_argument("--package-dir", type=Path, action="append", default=[])
    build_rec.add_argument("--uri")
    build_rec.add_argument("--user")
    build_rec.add_argument("--password")
    build_rec.add_argument("--database")

    rec = subparsers.add_parser("recommend")
    rec.add_argument("--index", type=Path, default=Path("artifacts/recommender/default"))
    rec.add_argument("--doc-id")
    rec.add_argument("--query")
    rec.add_argument("--mode", choices=("hybrid", "tfidf", "specter2", "graph"), default="hybrid")
    rec.add_argument("--k", type=int, default=5)
    rec.add_argument("--weights")
    rec.add_argument("--splits")
    rec.add_argument("--only-with-title", action="store_true")
    rec.add_argument("--device", default="auto")

    bench = subparsers.add_parser("build-rec-benchmark")
    bench.add_argument("--out", type=Path, default=Path("data/interim/recommender/citation_benchmark"))
    bench.add_argument("--max-works", type=int, default=50)
    bench.add_argument("--min-relevant", type=int, default=2)
    bench.add_argument("--package-dir", type=Path, action="append", default=[])
    bench.add_argument("--ner-predictor")
    bench.add_argument("--relation-predictor")
    bench.add_argument("--predictor-arg", action="append", default=[])

    eval_rec = subparsers.add_parser("evaluate-recommender")
    eval_rec.add_argument("--benchmark", type=Path, required=True)
    eval_rec.add_argument("--docs", type=Path)
    eval_rec.add_argument("--index", type=Path, default=Path("artifacts/recommender/default"))
    eval_rec.add_argument("--out", type=Path, default=Path("artifacts/metrics/recommender"))
    eval_rec.add_argument("--model", default="allenai/specter2_base")
    eval_rec.add_argument("--device", default="auto")
    eval_rec.add_argument("--batch-size", type=int, default=16)
    eval_rec.add_argument("--ks", default="5,10")
    eval_rec.add_argument("--weights")
    eval_rec.add_argument("--tune-weights", action="store_true")
    eval_rec.add_argument("--no-mask-citations", action="store_true")

    serve_api = subparsers.add_parser("serve-api")
    serve_api.add_argument("--host", default="127.0.0.1")
    serve_api.add_argument("--port", type=int, default=8000)
    serve_api.add_argument("--reload", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "audit-data":
        return _audit_data(args.corpus)
    if args.command == "prepare-scierc":
        if args.stage == "canonical":
            return _prepare_scierc_canonical()
        if args.stage == "ner":
            return _prepare_scierc_ner()
        if args.stage == "relations":
            return _prepare_scierc_relations()
        return _prepare_scierc_graph()
    if args.command == "prepare-scier":
        stages = (args.stage,) if args.stage else ("canonical", "ner", "relations")
        for stage in stages:
            if stage == "canonical":
                _prepare_scier_canonical()
            elif stage == "ner":
                _prepare_scier_ner()
            else:
                _prepare_scier_relations()
        return 0
    if args.command == "train-crf":
        return _train_baseline("crf", args.corpus)
    if args.command == "train-re":
        return _train_baseline("re", args.corpus)
    if args.command == "freeze":
        return _freeze_scier()
    if args.command == "predict-baselines":
        return _predict_baselines(args.corpus, args.split, args.allow_reread)
    if args.command == "ingest-pdf":
        return _ingest_pdf(args)
    if args.command == "load-graph":
        return _load_graph(args)
    if args.command == "build-recommender":
        return _build_recommender(args)
    if args.command == "recommend":
        return _recommend(args)
    if args.command == "build-rec-benchmark":
        return _build_rec_benchmark(args)
    if args.command == "evaluate-recommender":
        return _evaluate_recommender(args)
    if args.command == "serve-api":
        return _serve_api(args)
    raise SystemExit(f"La commande '{args.command}' sera implémentée dans une phase ultérieure.")


if __name__ == "__main__":
    raise SystemExit(main())
