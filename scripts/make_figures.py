"""Génère les figures de docs/figures/ à partir des fichiers du projet."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
SOURCES: list[tuple[str, list[str]]] = []


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(path)
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _record(name: str, paths: list[Path]) -> None:
    SOURCES.append((name, [_rel(path) for path in paths]))


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=140)
    plt.close(fig)


def _parse_md_table(text: str, header_startswith: str) -> list[list[str]]:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.startswith(header_startswith):
            start = index
            break
    if start is None:
        raise ValueError(f"Tableau introuvable : {header_startswith}")
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)
    return rows


def figure_corpus_size() -> None:
    scierc_audit = ROOT / "artifacts" / "data_audit_scierc.json"
    scier_audit = ROOT / "artifacts" / "data_audit_scier.json"
    scierc_ner = ROOT / "data" / "processed" / "scierc" / "v1" / "ner" / "stats.json"
    scier_ner = ROOT / "data" / "processed" / "scier" / "v1" / "ner" / "stats.json"
    scierc_graph = ROOT / "data" / "processed" / "scierc" / "v1" / "graph" / "MANIFEST.json"
    scier_rel = ROOT / "data" / "processed" / "scier" / "v1" / "relations" / "MANIFEST.json"
    paths = [scierc_audit, scier_audit, scierc_ner, scier_ner, scierc_graph, scier_rel]
    scierc_docs = _read_json(scierc_audit)["splits"]
    scier_docs = _read_json(scier_audit)["splits"]
    scierc_stats = _read_json(scierc_ner)
    scier_stats = _read_json(scier_ner)
    scierc_rel = _read_json(scierc_graph)["verification"]
    scier_gold = _read_json(scier_rel)["verification"]

    metrics = ("documents", "phrases", "entités", "relations")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for axis, title, splits, docs, stats, relations in (
        (
            axes[0],
            "SciERC",
            ("train", "dev", "test"),
            scierc_docs,
            scierc_stats,
            {split: scierc_rel[split]["relations_unique"] for split in ("train", "dev", "test")},
        ),
        (
            axes[1],
            "SciER",
            ("train", "dev", "test", "test_ood"),
            scier_docs,
            scier_stats,
            {split: scier_gold[split]["unique_gold_relations"] for split in ("train", "dev", "test", "test_ood")},
        ),
    ):
        x = np.arange(len(splits))
        width = 0.18
        series = {
            "documents": [docs[split]["documents"] for split in splits],
            "phrases": [stats[split]["sentences"] for split in splits],
            "entités": [stats[split]["entities"] for split in splits],
            "relations": [relations[split] for split in splits],
        }
        for offset, name in enumerate(metrics):
            axis.bar(x + (offset - 1.5) * width, series[name], width, label=name)
        axis.set_xticks(x)
        axis.set_xticklabels(splits)
        axis.set_title(title)
        axis.set_ylabel("compte, échelle log")
        axis.set_yscale("log")
        axis.legend(fontsize=8)
    fig.suptitle("Taille des corpus par split")
    name = "01_corpus_size_by_split.png"
    _save(fig, name)
    _record(name, paths)


def figure_train_types() -> None:
    scierc_ner = ROOT / "data" / "processed" / "scierc" / "v1" / "ner" / "stats.json"
    scier_ner = ROOT / "data" / "processed" / "scier" / "v1" / "ner" / "stats.json"
    scierc_rel = ROOT / "data" / "processed" / "scierc" / "v1" / "relations" / "stats.json"
    scier_rel = ROOT / "data" / "processed" / "scier" / "v1" / "relations" / "stats.json"
    paths = [scierc_ner, scier_ner, scierc_rel, scier_rel]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    panels = (
        (axes[0, 0], "SciERC entités train", _read_json(scierc_ner)["train"]["entities_by_type"]),
        (axes[0, 1], "SciER entités train", _read_json(scier_ner)["train"]["entities_by_type"]),
        (
            axes[1, 0],
            "SciERC relations train",
            {k: v for k, v in _read_json(scierc_rel)["train"]["by_label"].items() if k != "no_relation"},
        ),
        (
            axes[1, 1],
            "SciER relations train",
            {k: v for k, v in _read_json(scier_rel)["train"]["by_label"].items() if k != "no_relation"},
        ),
    )
    for axis, title, counts in panels:
        labels = list(counts)
        axis.bar(labels, [counts[label] for label in labels])
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=45)
        axis.set_ylabel("compte")
    fig.suptitle("Distribution des types, train seulement")
    name = "02_train_type_distribution.png"
    _save(fig, name)
    _record(name, paths)


def _sentence_lengths(path: Path) -> list[int]:
    lengths = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        lengths.append(len(row["tokens"]))
    return lengths


def figure_sentence_length() -> None:
    scierc_train = ROOT / "data" / "processed" / "scierc" / "v1" / "ner" / "train.jsonl"
    scier_train = ROOT / "data" / "processed" / "scier" / "v1" / "ner" / "train.jsonl"
    paths = [scierc_train, scier_train]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for axis, title, path in (
        (axes[0], "SciERC train", scierc_train),
        (axes[1], "SciER train", scier_train),
    ):
        lengths = _sentence_lengths(path)
        axis.hist(lengths, bins=30, color="#3b6ea5")
        axis.set_title(title)
        axis.set_xlabel("tokens par phrase")
        axis.set_ylabel("phrases")
    fig.suptitle("Longueur des phrases, train")
    name = "03_train_sentence_length.png"
    _save(fig, name)
    _record(name, paths)


def _prf_bars(axis, labels: list[str], precision: list[float], recall: list[float], f1: list[float], title: str) -> None:
    x = np.arange(len(labels))
    width = 0.25
    axis.bar(x - width, precision, width, label="précision")
    axis.bar(x, recall, width, label="rappel")
    axis.bar(x + width, f1, width, label="F1")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend(fontsize=8)


def figure_baselines() -> None:
    paths = [
        ROOT / "artifacts" / "metrics" / "baselines" / "crf_test_flat" / "metrics.json",
        ROOT / "artifacts" / "metrics" / "baselines" / "lr_gold_test_11" / "metrics.json",
        ROOT / "artifacts" / "metrics" / "baselines_scier" / "crf_test_flat" / "metrics.json",
        ROOT / "artifacts" / "metrics" / "baselines_scier" / "lr_gold_test_11" / "metrics.json",
    ]
    scierc_ner = _read_json(paths[0])["metrics"]["per_type"]
    scierc_re = _read_json(paths[1])["metrics"]["per_label"]
    scier_ner = _read_json(paths[2])["metrics"]["per_type"]
    scier_re = _read_json(paths[3])["metrics"]["per_label"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    for axis, title, table in (
        (axes[0, 0], "SciERC CRF par type, test flat", scierc_ner),
        (axes[0, 1], "SciER CRF par type, test flat", scier_ner),
        (axes[1, 0], "SciERC LR gold par relation, test", scierc_re),
        (axes[1, 1], "SciER LR gold par relation, test", scier_re),
    ):
        labels = list(table)
        _prf_bars(
            axis,
            labels,
            [table[label]["precision"] for label in labels],
            [table[label]["recall"] for label in labels],
            [table[label]["f1"] for label in labels],
            title,
        )
    fig.suptitle("Baselines : précision, rappel et F1")
    name = "04_baseline_scores.png"
    _save(fig, name)
    _record(name, paths)


def figure_distance_recall() -> None:
    path = ROOT / "docs" / "error_analysis_baselines.md"
    text = path.read_text(encoding="utf-8")
    recall_rows = _parse_md_table(text, "| Distance | Relations gold | Retrouvées | Manquées | Taux de rappel |")
    wald_rows = _parse_md_table(text, "| Distance | Demi-largeur (points) | Intervalle à 95 % |")
    labels = [row[0] for row in recall_rows]
    recall = [float(row[4]) for row in recall_rows]
    lows = []
    highs = []
    for row in wald_rows:
        match = re.fullmatch(r"\[([^,]+), ([^\]]+)\]", row[2])
        if match is None:
            raise ValueError(row[2])
        lows.append(float(match.group(1)))
        highs.append(float(match.group(2)))
    yerr = np.vstack([np.array(recall) - np.array(lows), np.array(highs) - np.array(recall)])
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.errorbar(labels, recall, yerr=yerr, fmt="o", capsize=4, color="#3b6ea5")
    axis.set_ylim(0, 1)
    axis.set_xlabel("distance en tokens")
    axis.set_ylabel("rappel")
    axis.set_title("SciERC test : rappel LR gold par distance")
    name = "05_recall_by_distance.png"
    _save(fig, name)
    _record(name, [path])


def figure_resolution() -> None:
    path = ROOT / "docs" / "resolution_report.md"
    text = path.read_text(encoding="utf-8")
    pop_match = re.search(
        r"Populations sur les 3 PDF, hors `garbled_text` : A = (\d+), B = (\d+), C = (\d+), D = (\d+)\. "
        r"Échantillon : A = (\d+), B = (\d+), C = (\d+), D = (\d+)\.",
        text,
    )
    if pop_match is None:
        raise ValueError("Populations de résolution introuvables")
    populations = [int(pop_match.group(i)) for i in range(1, 5)]
    samples = [int(pop_match.group(i)) for i in range(5, 9)]
    rows = _parse_md_table(text, "| Strate | Quantité mesurée | k | n | proportion | Wilson 95 % |")
    labels = [row[0] for row in rows]
    proportions = [float(row[4]) for row in rows]
    lows = []
    highs = []
    for row in rows:
        match = re.fullmatch(r"\[([^,]+), ([^\]]+)\]", row[5])
        if match is None:
            raise ValueError(row[5])
        lows.append(max(0.0, float(match.group(1))))
        highs.append(min(1.0, float(match.group(2))))
    yerr = np.vstack([np.array(proportions) - np.array(lows), np.array(highs) - np.array(proportions)])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(4)
    axes[0].bar(x - 0.18, populations, 0.36, label="population")
    axes[0].bar(x + 0.18, samples, 0.36, label="échantillon")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["A", "B", "C", "D"])
    axes[0].set_yscale("log")
    axes[0].set_title("Tailles par strate, échelle log")
    axes[0].legend()
    axes[1].errorbar(labels, proportions, yerr=yerr, fmt="o", capsize=4, color="#3b6ea5")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Proportion annotée et Wilson 95 %")
    fig.suptitle("Résolution d'entités")
    name = "06_resolution_strata.png"
    _save(fig, name)
    _record(name, [path])


def _pdf_labels() -> dict[str, str]:
    labels = {}
    pdf_dir = ROOT / "data" / "pdfs_local"
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        labels[digest] = pdf.stem
    return labels


def figure_ingestion() -> None:
    package_root = ROOT / "data" / "processed" / "ingestion" / "v1"
    interim_root = ROOT / "data" / "interim" / "ingestion"
    pdf_labels = _pdf_labels()
    packages = sorted(
        (path for path in package_root.iterdir() if path.is_dir()),
        key=lambda path: pdf_labels.get(path.name, path.name),
    )
    if len(packages) != 3:
        raise RuntimeError(f"3 paquets attendus, {len(packages)} trouvés")
    labels = []
    sentences = []
    entities_before = []
    entities_after = []
    entities_after_garbled = []
    relations_before = []
    relations_after = []
    paths: list[Path] = []
    for package in packages:
        manifest = package / "MANIFEST.json"
        manifest_data = _read_json(manifest)
        for required in ("sentences.jsonl", "entities.jsonl", "relations.jsonl"):
            if required not in manifest_data["files"]:
                raise KeyError(f"{required} absent de {manifest}")
        interim = interim_root / package.name
        sentence_path = package / "sentences.jsonl"
        entity_before_path = interim / "entities.jsonl"
        entity_filtered_path = interim / "entities_filtered.jsonl"
        entity_garbled_path = interim / "entities_garbled.jsonl"
        entity_package_path = package / "entities.jsonl"
        relation_kept_path = interim / "relations.jsonl"
        relation_below_path = interim / "relations_below_threshold.jsonl"
        relation_filtered_path = interim / "relations_filtered.jsonl"
        paths.extend(
            [
                manifest,
                sentence_path,
                entity_before_path,
                entity_filtered_path,
                entity_garbled_path,
                entity_package_path,
                relation_kept_path,
                relation_below_path,
                relation_filtered_path,
            ]
        )
        labels.append(pdf_labels.get(package.name, package.name[:12]))
        sentences.append(_count_jsonl(sentence_path))
        entities_before.append(_count_jsonl(entity_before_path))
        entities_after.append(_count_jsonl(entity_filtered_path))
        entities_after_garbled.append(_count_jsonl(entity_package_path))
        relations_before.append(_count_jsonl(relation_kept_path) + _count_jsonl(relation_below_path))
        relations_after.append(_count_jsonl(relation_filtered_path))
    x = np.arange(len(labels))
    width = 0.12
    fig, axis = plt.subplots(figsize=(10.4, 4.8))
    series = (
        ("phrases", sentences),
        ("entités avant", entities_before),
        ("entités après filtrage", entities_after),
        ("entités après garbled_text", entities_after_garbled),
        ("relations avant", relations_before),
        ("relations après filtrage", relations_after),
    )
    for offset, (name, values) in enumerate(series):
        axis.bar(x + (offset - 2.5) * width, values, width, label=name)
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("compte")
    axis.set_title("Ingestion des 3 PDF, avant et après filtrage")
    axis.legend(fontsize=8)
    name = "07_ingestion_filter_counts.png"
    _save(fig, name)
    _record(name, paths)


def write_sources() -> None:
    lines = [
        "# Sources des figures",
        "",
        "Les figures 01 à 07 sont produites par `scripts/make_figures.py`. Les fichiers ci-dessous sont ceux lus pour tracer chaque figure.",
        "",
        "## `00_flux_bout_en_bout.png`",
        "",
        "Schéma du flux décrit dans `docs/GUIDE.md`. Les étapes, modules, commandes et sorties viennent de ce guide, du `README.md` et de `src/rke/cli.py`.",
        "",
        "",
    ]
    for name, paths in SOURCES:
        lines.append(f"## `{name}`")
        lines.append("")
        for path in paths:
            lines.append(f"- `{path}`")
        lines.append("")
    (FIGURES / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    figure_corpus_size()
    figure_train_types()
    figure_sentence_length()
    figure_baselines()
    figure_distance_recall()
    figure_resolution()
    figure_ingestion()
    write_sources()
    print(f"{len(SOURCES)} figures écrites dans docs/figures/")


if __name__ == "__main__":
    main()
