"""Réglage dev et entraînement des baselines, sans lecture de test ni de test_ood."""

from __future__ import annotations

import itertools
import json
import platform
import random
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn_crfsuite
import spacy
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler, OneHotEncoder

from rke.baselines.features import crf_sentence_features, relation_feature_row
from rke.baselines.models import CrfNerPredictor, LogisticRelationPredictor, sentence_text
from rke.evaluation.io import read_jsonl, sha256, write_jsonl


CATEGORICAL_COLUMNS = ["head_type", "tail_type", "type_pair", "distance_bin", "orientation", "spans_overlap"]
NUMERIC_COLUMNS = ["distance", "sentence_length"]


def _require_corpus(corpus: str) -> str:
    if corpus not in {"scierc", "scier"}:
        raise ValueError(f"Corpus de baseline inconnu : {corpus}.")
    return corpus


def _corpus_config(config: dict[str, Any], corpus: str) -> dict[str, Any]:
    if corpus == "scier":
        if "scier" not in config:
            raise ValueError("La grille SciER est absente de configs/models/baselines.json.")
        return config["scier"]
    return config


def _ner_dir(project: Path, corpus: str) -> Path:
    return project / "data" / "processed" / corpus / "v1" / "ner"


def _rel_dir(project: Path, corpus: str) -> Path:
    return project / "data" / "processed" / corpus / "v1" / "relations"


def _model_root(project: Path, corpus: str) -> Path:
    root = project / "artifacts" / "models"
    return root if corpus == "scierc" else root / "scier"


def _read_dev_split(path: Path) -> list[dict[str, Any]]:
    if path.name not in {"train.jsonl", "dev.jsonl"}:
        raise ValueError(f"Lecture interdite avant le gel : {path}.")
    if path.parent.name in {"test", "test_ood"} or path.stem in {"test", "test_ood"}:
        raise ValueError(f"Lecture interdite avant le gel : {path}.")
    return read_jsonl(path)


def _grid(values: dict[str, list[Any]]) -> list[dict[str, Any]]:
    return [dict(zip(values, combo)) for combo in itertools.product(*(values[key] for key in values))]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _run_evaluate(project: Path, arguments: list[str], out: Path) -> dict[str, Any]:
    subprocess.run(
        [sys.executable, "-m", "rke.cli", "evaluate", *arguments, "--out", str(out)],
        cwd=project,
        check=True,
    )
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def _manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _versions() -> dict[str, str]:
    import sklearn

    return {
        "python": platform.python_version(),
        "spacy": spacy.__version__,
        "sklearn_crfsuite": "0.5.0",
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
    }


def _sentence_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "text": sentence_text(row),
    }


def train_crf(project: Path, config: dict[str, Any], corpus: str = "scierc") -> dict[str, Any]:
    """Règle la CRF sur dev, sauvegarde le modèle et gèle avant toute lecture de test."""

    corpus = _require_corpus(corpus)
    corpus_config = _corpus_config(config, corpus)
    data = _ner_dir(project, corpus)
    artifact = _model_root(project, corpus) / "crf"
    artifact.mkdir(parents=True, exist_ok=True)
    _set_seed(int(config["seed"]))
    nlp = spacy.load("en_core_web_sm")
    train = _read_dev_split(data / "train.jsonl")
    dev = _read_dev_split(data / "dev.jsonl")
    x_train = [crf_sentence_features(row["tokens"], nlp) for row in train]
    y_train = [row["bio_tags"] for row in train]
    results = []
    for params in _grid(corpus_config["crf"]["grid"]):
        model = sklearn_crfsuite.CRF(algorithm="lbfgs", all_possible_transitions=True, **params)
        model.fit(x_train, y_train)
        predictor = CrfNerPredictor(model, nlp, "tuning", int(config["seed"]))
        pred = artifact / f"dev_{len(results)}.jsonl"
        write_jsonl(pred, predictor.predict_rows(dev))
        report = _run_evaluate(
            project,
            ["ner", "--gold", str(data / "dev.jsonl"), "--pred", str(pred), "--truth", "flat"],
            artifact / f"eval_dev_{len(results)}",
        )
        results.append({"params": params, "dev_f1": report["metrics"]["f1"], "metrics_path": str((artifact / f"eval_dev_{len(results)}" / "metrics.json").relative_to(project))})
        print(json.dumps({"corpus": corpus, "model": "crf", "index": len(results) - 1, "params": params, "dev_f1": report["metrics"]["f1"]}, ensure_ascii=False), flush=True)
    best = max(results, key=lambda row: row["dev_f1"])
    model = sklearn_crfsuite.CRF(algorithm="lbfgs", all_possible_transitions=True, **best["params"])
    model.fit(x_train, y_train)
    bundle = {
        "model": model,
        "spacy_model": "en_core_web_sm",
        "model_version": f"{corpus}-crf-v1",
        "seed": int(config["seed"]),
        "features": "lower, shape, prefixes/suffixes 2-4, digit/hyphen/punct, POS spaCy, fenêtre ±2, frontières",
        "hyperparameters": best["params"],
    }
    model_path = artifact / "crf.joblib"
    joblib.dump(bundle, model_path)
    frozen = {
        "frozen_at": _now(),
        "frozen_before_test": True,
        "hyperparameters": best["params"],
        "dev_f1": best["dev_f1"],
        "model_sha256": {"crf.joblib": sha256(model_path)},
        "command": f"python -m rke.cli train-crf --corpus {corpus}",
        "grid": results,
        "best": best,
    }
    _manifest(artifact / "frozen.json", frozen)
    predictor = CrfNerPredictor.load(model_path)
    dev_pred = artifact / "dev_best.jsonl"
    write_jsonl(dev_pred, predictor.predict_rows(dev))
    write_jsonl(artifact / "dev_entities.jsonl", predictor.predict([_sentence_record(row) for row in dev]))
    dev_flat = _run_evaluate(
        project,
        ["ner", "--gold", str(data / "dev.jsonl"), "--pred", str(dev_pred), "--truth", "flat"],
        artifact / "dev_report_flat",
    )
    dev_full = _run_evaluate(
        project,
        [
            "ner",
            "--gold",
            str(data / "dev.jsonl"),
            "--pred",
            str(dev_pred),
            "--truth",
            "full",
            "--full-entities",
            str(project / "data" / "interim" / corpus / "dev" / "entities.jsonl"),
        ],
        artifact / "dev_report_full",
    )
    _manifest(
        artifact / "MANIFEST.json",
        {
            "artifact": "crf.joblib",
            "sha256": sha256(model_path),
            "data_sha256": {name: sha256(data / f"{name}.jsonl") for name in ("train", "dev")},
            "config": corpus_config["crf"],
            "corpus": corpus,
            "versions": _versions(),
            "grid": results,
            "best": best,
            "frozen_at": frozen["frozen_at"],
            "dev_flat": dev_flat["metrics"],
            "dev_full": dev_full["metrics"],
        },
    )
    return {"artifact": artifact, "grid": results, "best": best, "dev_flat": dev_flat, "dev_full": dev_full, "frozen": frozen}


def _sample(rows: list[dict[str, Any]], ratio: float | None, seed: int) -> list[dict[str, Any]]:
    if ratio is None:
        return rows
    positives = [row for row in rows if row["label"] != "no_relation"]
    negatives = [row for row in rows if row["label"] == "no_relation"]
    keep = min(len(negatives), int(len(positives) * ratio))
    return positives + random.Random(seed).sample(negatives, keep)


def _feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([relation_feature_row(row) for row in rows])


def _fit_lr(rows: list[dict[str, Any]], params: dict[str, Any], seed: int, corpus: str = "scierc") -> dict[str, Any]:
    _set_seed(seed)
    sampled = _sample(rows, params["negative_ratio"], seed)
    frame = _feature_frame(sampled)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),
                "text",
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("num", MaxAbsScaler(), NUMERIC_COLUMNS),
        ]
    )
    encoder = LabelEncoder()
    labels = encoder.fit_transform([row["label"] for row in sampled])
    classifier = LogisticRegression(
        C=params["C"],
        class_weight=params["class_weight"],
        max_iter=1000,
        random_state=seed,
    )
    classifier.fit(preprocessor.fit_transform(frame), labels)
    return {
        "preprocessor": preprocessor,
        "vectorizer": preprocessor.named_transformers_["text"],
        "classifier": classifier,
        "label_encoder": encoder,
        "rejection_threshold": params["rejection_threshold"],
        "model_version": f"{corpus}-lr-v1",
        "seed": seed,
        "hyperparameters": params,
        "features": "TF-IDF tokens_between+phrase masquée, types, distance, orientation, contexte",
    }


def _pipeline_predictions(
    ner_predictor: CrfNerPredictor,
    relation_predictor: LogisticRelationPredictor,
    sentences: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = [_sentence_record(row) for row in sentences]
    entities = ner_predictor.predict(records)
    by_sentence: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entity in entities:
        by_sentence.setdefault((entity["doc_id"], entity["sentence_id"]), []).append(entity)
    relations: list[dict[str, Any]] = []
    for sentence in records:
        relations.extend(
            relation_predictor.predict(sentence, by_sentence.get((sentence["doc_id"], sentence["sentence_id"]), []))
        )
    return entities, relations


def train_re(project: Path, config: dict[str, Any], corpus: str = "scierc") -> dict[str, Any]:
    """Règle la LR sur dev avec trois graines, gèle, et n'évalue que dev."""

    corpus = _require_corpus(corpus)
    corpus_config = _corpus_config(config, corpus)
    data = _rel_dir(project, corpus)
    ner_data = _ner_dir(project, corpus)
    artifact = _model_root(project, corpus) / "logistic_regression"
    artifact.mkdir(parents=True, exist_ok=True)
    train = _read_dev_split(data / "train.jsonl")
    dev = _read_dev_split(data / "dev.jsonl")
    seeds = list(corpus_config["logistic_regression"]["seeds"])
    results = []
    for params in _grid(corpus_config["logistic_regression"]["grid"]):
        seed_rows = []
        for seed in seeds:
            bundle = _fit_lr(train, params, seed, corpus)
            pred = artifact / f"dev_{len(results)}_{seed}.jsonl"
            write_jsonl(pred, LogisticRelationPredictor(bundle).predict_pairs(dev))
            report = _run_evaluate(
                project,
                ["re", "--mode", "gold", "--gold", str(data / "dev.jsonl"), "--pred", str(pred)],
                artifact / f"eval_dev_{len(results)}_{seed}",
            )
            seed_rows.append(
                {
                    "seed": seed,
                    "dev_strict_f1": report["metrics"]["strict"]["f1"],
                    "dev_bounds_only_f1": report["metrics"]["bounds_only"]["f1"],
                    "metrics_path": str((artifact / f"eval_dev_{len(results)}_{seed}" / "metrics.json").relative_to(project)),
                }
            )
        scores = [row["dev_strict_f1"] for row in seed_rows]
        results.append(
            {
                "params": params,
                "dev_f1_mean": statistics.mean(scores),
                "dev_f1_std": statistics.pstdev(scores),
                "seeds": seed_rows,
            }
        )
        print(json.dumps({"corpus": corpus, "model": "lr", "index": len(results) - 1, "params": params, "dev_f1_mean": results[-1]["dev_f1_mean"]}, ensure_ascii=False), flush=True)
    best = max(results, key=lambda row: row["dev_f1_mean"])
    model_hashes: dict[str, str] = {}
    final = []
    ner_predictor = CrfNerPredictor.load(_model_root(project, corpus) / "crf" / "crf.joblib")
    dev_sentences = _read_dev_split(ner_data / "dev.jsonl")
    for seed in seeds:
        bundle = _fit_lr(train, best["params"], seed, corpus)
        path = artifact / f"lr_seed_{seed}.joblib"
        joblib.dump(bundle, path)
        model_hashes[path.name] = sha256(path)
        predictor = LogisticRelationPredictor.load(path)
        dev_pred = artifact / f"dev_best_{seed}.jsonl"
        write_jsonl(dev_pred, predictor.predict_pairs(dev))
        gold_report = _run_evaluate(
            project,
            ["re", "--mode", "gold", "--gold", str(data / "dev.jsonl"), "--pred", str(dev_pred)],
            artifact / f"dev_report_gold_{seed}",
        )
        pipeline_entities, pipeline_relations = _pipeline_predictions(ner_predictor, predictor, dev_sentences)
        entities_path = artifact / f"pipeline_entities_dev_{seed}.jsonl"
        relations_path = artifact / f"pipeline_relations_dev_{seed}.jsonl"
        write_jsonl(entities_path, pipeline_entities)
        write_jsonl(relations_path, pipeline_relations)
        pipeline_report = _run_evaluate(
            project,
            [
                "re",
                "--mode",
                "pipeline",
                "--gold",
                str(data / "dev.jsonl"),
                "--pred-entities",
                str(entities_path),
                "--pred-relations",
                str(relations_path),
                "--gold-predictions",
                str(dev_pred),
            ],
            artifact / f"dev_report_pipeline_{seed}",
        )
        final.append({"seed": seed, "dev_gold": gold_report["metrics"], "dev_pipeline": pipeline_report["metrics"]})
    frozen = {
        "frozen_at": _now(),
        "frozen_before_test": True,
        "hyperparameters": best["params"],
        "dev_f1_mean": best["dev_f1_mean"],
        "dev_f1_std": best["dev_f1_std"],
        "model_sha256": model_hashes,
        "command": f"python -m rke.cli train-re --corpus {corpus}",
        "grid": results,
        "best": best,
        "seeds": seeds,
    }
    _manifest(artifact / "frozen.json", frozen)
    _manifest(
        artifact / "MANIFEST.json",
        {
            "artifacts": [f"lr_seed_{seed}.joblib" for seed in seeds],
            "sha256": model_hashes,
            "data_sha256": {name: sha256(data / f"{name}.jsonl") for name in ("train", "dev")},
            "grid": results,
            "best": best,
            "final_dev": final,
            "versions": _versions(),
            "frozen_at": frozen["frozen_at"],
            "corpus": corpus,
        },
    )
    return {"artifact": artifact, "grid": results, "best": best, "final": final, "frozen": frozen}


def write_combined_freeze(project: Path) -> dict[str, Any]:
    """Écrit le gel commun après les deux entraînements et avant toute lecture de test."""

    crf_frozen = json.loads((project / "artifacts" / "models" / "crf" / "frozen.json").read_text(encoding="utf-8"))
    lr_frozen = json.loads((project / "artifacts" / "models" / "logistic_regression" / "frozen.json").read_text(encoding="utf-8"))
    payload = {
        "frozen_at": _now(),
        "frozen_before_test": True,
        "crf": {
            "hyperparameters": crf_frozen["hyperparameters"],
            "model_sha256": crf_frozen["model_sha256"],
            "frozen_at": crf_frozen["frozen_at"],
        },
        "logistic_regression": {
            "hyperparameters": lr_frozen["hyperparameters"],
            "model_sha256": lr_frozen["model_sha256"],
            "frozen_at": lr_frozen["frozen_at"],
            "seeds": lr_frozen["seeds"],
        },
    }
    path = project / "artifacts" / "models" / "frozen_baselines.json"
    _manifest(path, payload)
    return payload


def predict_split(project: Path, split: str) -> dict[str, str]:
    """Produit les prédictions d'un split à partir des modèles gelés."""

    if split not in {"dev", "test"}:
        raise ValueError(f"Split non pris en charge : {split}.")
    freeze_path = project / "artifacts" / "models" / "frozen_baselines.json"
    if not freeze_path.is_file():
        raise FileNotFoundError("Le fichier de gel est absent : aucune prédiction n'est écrite.")
    ner_data = project / "data" / "processed" / "scierc" / "v1" / "ner"
    rel_data = project / "data" / "processed" / "scierc" / "v1" / "relations"
    out = project / "artifacts" / "predictions" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    sentences = read_jsonl(ner_data / f"{split}.jsonl")
    pairs = read_jsonl(rel_data / f"{split}.jsonl")
    crf = CrfNerPredictor.load(project / "artifacts" / "models" / "crf" / "crf.joblib")
    ner_pred = out / f"crf_{split}.jsonl"
    ner_entities = out / f"crf_entities_{split}.jsonl"
    write_jsonl(ner_pred, crf.predict_rows(sentences))
    write_jsonl(ner_entities, crf.predict([_sentence_record(row) for row in sentences]))
    written = {"ner": str(ner_pred.relative_to(project)), "ner_entities": str(ner_entities.relative_to(project))}
    seeds = json.loads((project / "artifacts" / "models" / "logistic_regression" / "frozen.json").read_text(encoding="utf-8"))["seeds"]
    for seed in seeds:
        predictor = LogisticRelationPredictor.load(project / "artifacts" / "models" / "logistic_regression" / f"lr_seed_{seed}.joblib")
        gold_pred = out / f"lr_gold_{split}_{seed}.jsonl"
        write_jsonl(gold_pred, predictor.predict_pairs(pairs))
        entities, relations = _pipeline_predictions(crf, predictor, sentences)
        entities_path = out / f"lr_pipeline_entities_{split}_{seed}.jsonl"
        relations_path = out / f"lr_pipeline_relations_{split}_{seed}.jsonl"
        write_jsonl(entities_path, entities)
        write_jsonl(relations_path, relations)
        written[f"gold_{seed}"] = str(gold_pred.relative_to(project))
        written[f"pipeline_entities_{seed}"] = str(entities_path.relative_to(project))
        written[f"pipeline_relations_{seed}"] = str(relations_path.relative_to(project))
    return written


def predict_scier_split(
    project: Path,
    split: str,
    *,
    allow_reread: bool = False,
    command: str | None = None,
) -> dict[str, str]:
    """Prédit un split SciER. `test` et `test_ood` passent par le gel."""

    from rke.baselines.freeze import authorize_protected_read, log_protected_read

    if split not in {"dev", "test", "test_ood"}:
        raise ValueError(f"Split SciER non pris en charge : {split}.")
    command = command or f"python -m rke.cli predict-baselines --corpus scier --split {split}"
    if allow_reread:
        command += " --allow-reread"
    ner_path = project / "data" / "processed" / "scier" / "v1" / "ner" / f"{split}.jsonl"
    rel_path = project / "data" / "processed" / "scier" / "v1" / "relations" / f"{split}.jsonl"
    if split in {"test", "test_ood"}:
        authorize_protected_read(project, split, allow_reread=allow_reread)
        log_protected_read(project, split, command, ner_path, allow_reread=allow_reread)
        log_protected_read(project, split, command, rel_path, allow_reread=allow_reread)
    model_root = project / "artifacts" / "models" / "scier"
    freeze_file = project / "artifacts" / "models" / "frozen_scier.json"
    if split != "dev" and not freeze_file.is_file():
        raise FileNotFoundError("Le fichier de gel SciER est absent : aucune prédiction n'est écrite.")
    out = project / "artifacts" / "predictions" / "baselines_scier"
    out.mkdir(parents=True, exist_ok=True)
    sentences = read_jsonl(ner_path)
    pairs = read_jsonl(rel_path)
    crf = CrfNerPredictor.load(model_root / "crf" / "crf.joblib")
    ner_pred = out / f"crf_{split}.jsonl"
    ner_entities = out / f"crf_entities_{split}.jsonl"
    write_jsonl(ner_pred, crf.predict_rows(sentences))
    write_jsonl(ner_entities, crf.predict([_sentence_record(row) for row in sentences]))
    written = {"ner": str(ner_pred.relative_to(project)), "ner_entities": str(ner_entities.relative_to(project))}
    seeds = json.loads((model_root / "logistic_regression" / "frozen.json").read_text(encoding="utf-8"))["seeds"]
    for seed in seeds:
        predictor = LogisticRelationPredictor.load(model_root / "logistic_regression" / f"lr_seed_{seed}.joblib")
        gold_pred = out / f"lr_gold_{split}_{seed}.jsonl"
        write_jsonl(gold_pred, predictor.predict_pairs(pairs))
        entities, relations = _pipeline_predictions(crf, predictor, sentences)
        entities_path = out / f"lr_pipeline_entities_{split}_{seed}.jsonl"
        relations_path = out / f"lr_pipeline_relations_{split}_{seed}.jsonl"
        write_jsonl(entities_path, entities)
        write_jsonl(relations_path, relations)
        written[f"gold_{seed}"] = str(gold_pred.relative_to(project))
        written[f"pipeline_entities_{seed}"] = str(entities_path.relative_to(project))
        written[f"pipeline_relations_{seed}"] = str(relations_path.relative_to(project))
    return written
