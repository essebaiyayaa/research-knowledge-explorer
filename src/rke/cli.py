"""Commandes de référence du projet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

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

        candidates = list((PROJECT_ROOT / "data" / "raw" / "scier").glob("SciER-*/SciER/PLM"))
        if len(candidates) != 1:
            raise SystemExit("Le dossier PLM SciER brut est introuvable ou ambigu.")
        report = audit_scier_directory(candidates[0])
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rke.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_scierc = subparsers.add_parser("prepare-scierc")
    prepare_scierc.add_argument("--stage", choices=("canonical", "ner", "relations", "graph"), required=True)
    for command in ("prepare-scier", "train-crf", "train-re", "ingest-pdf"):
        subparsers.add_parser(command)
    audit = subparsers.add_parser("audit-data")
    audit.add_argument("--corpus", choices=("scier", "scierc"), required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--demo", action="store_true")
    evaluate.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    evaluate.add_argument("--output-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate" and args.demo:
        return _write_demo_outputs(args.config, args.output_dir)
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
    if args.command == "evaluate":
        raise SystemExit("L'évaluation réelle sera implémentée à l'étape 5.")
    raise SystemExit(f"La commande '{args.command}' sera implémentée dans une phase ultérieure.")


if __name__ == "__main__":
    raise SystemExit(main())
