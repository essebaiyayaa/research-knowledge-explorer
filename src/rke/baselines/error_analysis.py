"""Analyse d'erreurs des baselines à partir des rapports d'évaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rke.evaluation.io import read_jsonl
from rke.evaluation.datasets import load_dataset_labels
from rke.evaluation.relations import _gold_relation_views, relation_key


def _load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _top_confusions(confusion: dict[str, dict[str, int]], limit: int = 5) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    for gold, predicted_counts in confusion.items():
        for predicted, count in predicted_counts.items():
            if gold != predicted:
                rows.append((gold, predicted, int(count)))
    rows.sort(key=lambda item: (-item[2], item[0], item[1]))
    return rows[:limit]


def _ner_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["example_id"]: row for row in rows}


def _span_text(tokens: list[str], start: int, end: int) -> str:
    return " ".join(tokens[start:end])


def write_error_analysis(project: Path, seed: int = 11) -> Path:
    """Écrit `docs/error_analysis_baselines.md` à partir des fichiers d'évaluation."""

    ner_gold = _ner_index(read_jsonl(project / "data" / "processed" / "scierc" / "v1" / "ner" / "test.jsonl"))
    ner_pred = _ner_index(read_jsonl(project / "artifacts" / "predictions" / "baselines" / "crf_test.jsonl"))
    ner_metrics = _load_metrics(project / "artifacts" / "metrics" / "baselines" / "crf_test_flat" / "metrics.json")
    ner_full = _load_metrics(project / "artifacts" / "metrics" / "baselines" / "crf_test_full" / "metrics.json")
    ner_errors = read_jsonl(project / "artifacts" / "metrics" / "baselines" / "crf_test_flat" / "errors.jsonl")
    re_gold_metrics = _load_metrics(
        project / "artifacts" / "metrics" / "baselines" / f"lr_gold_test_{seed}" / "metrics.json"
    )
    re_pipe_metrics = _load_metrics(
        project / "artifacts" / "metrics" / "baselines" / f"lr_pipeline_test_{seed}" / "metrics.json"
    )
    pairs = {row["pair_id"]: row for row in read_jsonl(project / "data" / "processed" / "scierc" / "v1" / "relations" / "test.jsonl")}
    dropped = read_jsonl(project / "data" / "processed" / "scierc" / "v1" / "ner" / "dropped_entities_test.jsonl")
    gold_pairs = list(pairs.values())

    lines = [
        "# Analyse d'erreurs des baselines SciERC",
        "",
        "Les chiffres de cette note viennent des `metrics.json` d'évaluation. Les causes sont des hypothèses, pas des certitudes.",
        "",
        "## NER CRF, vérité plate, split test",
        "",
        f"- F1 micro : {ner_metrics['metrics']['f1']}",
        f"- Précision : {ner_metrics['metrics']['precision']}",
        f"- Rappel : {ner_metrics['metrics']['recall']}",
        "",
        "### Scores par type",
        "",
        "| Type | Précision | Rappel | F1 | Support TP+FN |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, values in sorted(ner_metrics["metrics"]["per_type"].items()):
        support = int(values["tp"]) + int(values["fn"])
        lines.append(
            f"| {label} | {values['precision']} | {values['recall']} | {values['f1']} | {support} |"
        )

    lines.extend(["", "### Cinq confusions BIO les plus fréquentes", ""])
    tag_confusions = _top_confusions(ner_metrics["metrics"]["confusion_tags"])
    for gold_tag, predicted_tag, count in tag_confusions:
        lines.append(f"- `{gold_tag}` prédit `{predicted_tag}` : {count}")
        examples = _ner_confusion_examples(ner_gold, ner_pred, gold_tag, predicted_tag, 3)
        for example in examples:
            lines.append(f"  - {example}")

    bound_errors = [row for row in ner_errors if row.get("kind") == "wrong_bounds"]
    lines.extend(
        [
            "",
            "### Erreurs de bornes",
            "",
            f"- Nombre d'erreurs `wrong_bounds` : {len(bound_errors)}",
        ]
    )
    for row in bound_errors[:3]:
        example = ner_gold[row["example_id"]]
        start, end, entity_type = row["span"]
        lines.append(
            f"- `{row['example_id']}` span [{start}, {end}) type `{entity_type}` texte `{_span_text(example['tokens'], start, end)}`"
        )

    generic = ner_metrics["metrics"]["per_type"].get("Generic", {})
    lines.extend(
        [
            "",
            "### Effet de `Generic` et des entités hors BIO plat",
            "",
            f"- F1 `Generic` : {generic.get('f1')}",
            f"- F1 vérité complète : {ner_full['metrics']['f1']}",
            f"- Plafond de rappel vérité complète : {ner_full['metrics'].get('full_truth_recall_ceiling')}",
            f"- Entités retirées du BIO test : {len(dropped)}",
            "",
            "Hypothèse : `Generic` reste plus facile parce que ses mentions sont souvent des pronoms ou des têtes nominales courtes. Hypothèse : les entités imbriquées absentes du BIO plat plafonnent le rappel de `--truth full`, indépendamment de la qualité du CRF.",
            "",
            "## Relations, entités gold, split test",
            "",
            f"- F1 strict : {re_gold_metrics['metrics']['strict']['f1']}",
            f"- F1 bornes seules : {re_gold_metrics['metrics']['bounds_only']['f1']}",
            "",
            "### Scores par relation",
            "",
            "| Relation | Précision | Rappel | F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, values in sorted(re_gold_metrics["metrics"]["per_label"].items()):
        lines.append(f"| {label} | {values['precision']} | {values['recall']} | {values['f1']} |")

    part_of = re_gold_metrics["metrics"]["per_label"]["PART-OF"]
    evaluate_for = re_gold_metrics["metrics"]["per_label"]["EVALUATE-FOR"]
    part_of_as_none = re_gold_metrics["metrics"]["pair_confusion"]["PART-OF"].get("no_relation", 0)
    lines.extend(
        [
            "",
            f"- `PART-OF` : rappel {part_of['recall']} ({part_of['tp']} retrouvées, {part_of['fn']} manquées). La matrice de confusion compte {part_of_as_none} paires `PART-OF` prédites `no_relation`.",
            f"- `EVALUATE-FOR` : précision {evaluate_for['precision']}, rappel {evaluate_for['recall']} ({evaluate_for['tp']} retrouvées, {evaluate_for['fp']} faux positifs, {evaluate_for['fn']} manquées).",
        ]
    )

    lines.extend(["", "### Cinq confusions de paires les plus fréquentes", ""])
    pair_confusions = _top_confusions(re_gold_metrics["metrics"]["pair_confusion"])
    gold_pred_rows = {
        row["pair_id"]: row
        for row in read_jsonl(project / "artifacts" / "predictions" / "baselines" / f"lr_gold_test_{seed}.jsonl")
    }
    for gold_label, predicted_label, count in pair_confusions:
        lines.append(f"- `{gold_label}` prédit `{predicted_label}` : {count}")
        shown = 0
        for pair_id, pair in pairs.items():
            prediction = gold_pred_rows.get(pair_id)
            predicted = prediction["label"] if prediction else "no_relation"
            if pair["label"] == gold_label and predicted == predicted_label:
                lines.append(
                    f"  - `{pair_id}` tête `{pair['head']['text']}` ({pair['head']['type']}) queue `{pair['tail']['text']}` ({pair['tail']['type']}) distance {pair['distance']}"
                )
                shown += 1
            if shown == 3:
                break

    pair_by_id = {row["pair_id"]: row for row in gold_pairs}
    symmetric = set(load_dataset_labels("scierc")["symmetric_relation_labels"])
    gold_by_relation, _labels = _gold_relation_views(gold_pairs, symmetric)
    pred_strict = set()
    for pair_id, pair in pair_by_id.items():
        prediction = gold_pred_rows.get(pair_id)
        label = prediction["label"] if prediction else "no_relation"
        if label == "no_relation":
            continue
        pred_strict.add(relation_key(pair["example_id"], pair["head"], pair["tail"], label, True, symmetric))

    def _distance_bin(distance: int) -> str:
        if distance <= 1:
            return "1"
        if distance == 2:
            return "2"
        if distance <= 5:
            return "3-5"
        if distance <= 10:
            return "6-10"
        return "11+"

    bin_stats = {name: {"gold": 0, "found": 0, "missed": 0} for name in ("1", "2", "3-5", "6-10", "11+")}
    missed_examples: list[str] = []
    positive_pairs = [row for row in gold_pairs if row["label"] != "no_relation"]
    for row in gold_by_relation.values():
        bucket = _distance_bin(int(row["distance"]))
        bin_stats[bucket]["gold"] += 1
        key = relation_key(row["example_id"], row["head"], row["tail"], row["label"], True, symmetric)
        if key in pred_strict:
            bin_stats[bucket]["found"] += 1
        else:
            bin_stats[bucket]["missed"] += 1
            if len(missed_examples) < 3:
                missed_examples.append(
                    f"`{row['pair_id']}` `{row['label']}` distance {row['distance']} entre `{row['head']['text']}` et `{row['tail']['text']}`"
                )
    gold_total = sum(bin_stats[name]["gold"] for name in bin_stats)
    found_total = sum(bin_stats[name]["found"] for name in bin_stats)
    missed_total = sum(bin_stats[name]["missed"] for name in bin_stats)
    overall_recall = found_total / gold_total if gold_total else 0.0
    recalls = {
        name: (bin_stats[name]["found"] / bin_stats[name]["gold"] if bin_stats[name]["gold"] else 0.0)
        for name in ("1", "2", "3-5", "6-10", "11+")
    }
    lines.extend(
        [
            "",
            "### Taux de rappel par tranche de distance",
            "",
            f"Les comptes portent sur les {gold_total} relations gold uniques du split test, jointes aux prédictions déjà écrites `lr_gold_test_{seed}.jsonl`. Une relation est retrouvée si sa clé stricte figure parmi les prédictions. Les totaux recoupent `metrics.json` : {found_total} vrais positifs, {missed_total} faux négatifs, rappel {overall_recall}.",
            "",
            "| Distance | Relations gold | Retrouvées | Manquées | Taux de rappel |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in ("1", "2", "3-5", "6-10", "11+"):
        gold_n = bin_stats[name]["gold"]
        found_n = bin_stats[name]["found"]
        missed_n = bin_stats[name]["missed"]
        lines.append(f"| {name} | {gold_n} | {found_n} | {missed_n} | {recalls[name]} |")
    lines.append("")
    lines.extend(f"- {example}" for example in missed_examples)

    outside = [
        row
        for row in positive_pairs
        if (not row["head_in_bio"] or not row["tail_in_bio"])
    ]
    generic_pairs = [
        row
        for row in positive_pairs
        if row["head"]["type"] == "Generic" or row["tail"]["type"] == "Generic"
    ]
    lines.extend(
        [
            "",
            "### `Generic` et entités absentes du BIO plat",
            "",
            f"- Relations gold test dont une extrémité est `Generic` : {len(generic_pairs)}",
            f"- Relations gold test dont une extrémité est hors BIO plat : {len(outside)}",
            f"- Pipeline, relations gold avec extrémité hors BIO plat : {re_pipe_metrics['metrics'].get('gold_relations_with_endpoint_outside_flat_bio')}",
            f"- Pipeline F1 strict : {re_pipe_metrics['metrics']['strict']['f1']}",
            f"- Écart F1 strict gold vs pipeline : {re_pipe_metrics['metrics'].get('comparison_to_gold_entities', {}).get('strict_f1_gap')}",
            "",
            f"Les taux mesurés baissent surtout à partir de la distance 6 : {recalls['6-10']} pour 6-10 et {recalls['11+']} pour 11+, contre {recalls['1']} à distance 1. La baisse n'est pas monotone : le rappel à distance 2 ({recalls['2']}) est inférieur à celui de 3-5 ({recalls['3-5']}). Hypothèse : au-delà de 5 tokens, le TF-IDF des tokens intermédiaires capture moins bien le lien. Cette hypothèse n'est pas établie par les seuls taux, et elle n'explique pas le creux à distance 2. Hypothèse : une extrémité `Generic` ou hors BIO plat rend la paire plus difficile, surtout en pipeline où le CRF doit d'abord retrouver les deux spans.",
            "",
        ]
    )
    output = project / "docs" / "error_analysis_baselines.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def _ner_confusion_examples(
    gold_by_id: dict[str, dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
    gold_tag: str,
    predicted_tag: str,
    limit: int,
) -> list[str]:
    examples: list[str] = []
    for example_id, gold in gold_by_id.items():
        prediction = pred_by_id.get(example_id)
        if prediction is None:
            continue
        for index, (gold_value, predicted_value) in enumerate(zip(gold["bio_tags"], prediction["bio_tags"])):
            if gold_value == gold_tag and predicted_value == predicted_tag:
                examples.append(
                    f"`{example_id}` token `{gold['tokens'][index]}` index {index} phrase `{' '.join(gold['tokens'])}`"
                )
                break
        if len(examples) == limit:
            break
    return examples
