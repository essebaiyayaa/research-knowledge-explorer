"""Write NER and RE predictions of a saved run, without retraining.

    conda run -n rl python scripts/dl_predictions.py --run artifacts/models/dl/scierc/scibert-mlp_seed42 --split test

Writes, in ``artifacts/metrics/dl/<corpus>/<run>/`` (docs/prediction_format.md):

    ner_<split>_predictions.jsonl       one BIO sequence per sentence
    re_gold_<split>_predictions.jsonl   one label per gold candidate pair

Same files and format as the notebook's test cell. Protocol: run ``--split test`` only once
the configuration is frozen on dev, then score with ``python -m rke.cli evaluate`` (the
commands are printed at the end).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rke.inference.bert_predictors import BertNerPredictor, BertRelationPredictor  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True, help="dev, test, or test_ood (SciER)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    card = json.loads((run_dir / "run_card.json").read_text(encoding="utf-8"))
    corpus = card["corpus"]
    data = ROOT / "data" / "processed" / corpus / "v1"
    out = ROOT / "artifacts" / "metrics" / "dl" / corpus / run_dir.name
    rel = lambda p: p.relative_to(ROOT).as_posix()  # noqa: E731

    ner_gold = data / "ner" / f"{args.split}.jsonl"
    ner = BertNerPredictor(model_path=run_dir, device=args.device)
    rows = [{k: v for k, v in row.items() if k != "entities"} for row in ner.predict_rows(read_jsonl(ner_gold))]
    ner_out = out / f"ner_{args.split}_predictions.jsonl"
    write_jsonl(ner_out, rows)
    del ner

    re_gold = data / "relations" / f"{args.split}.jsonl"
    re = BertRelationPredictor(model_path=run_dir, device=args.device)
    re_out = out / f"re_gold_{args.split}_predictions.jsonl"
    write_jsonl(re_out, re.predict_pairs(read_jsonl(re_gold)))

    print(f"wrote {rel(ner_out)} and {rel(re_out)}\n\nScore them with:")
    print(f"python -m rke.cli evaluate ner --gold {rel(ner_gold)} --pred {rel(ner_out)} --out {rel(out / f'eval_ner_{args.split}')}")
    print(f"python -m rke.cli evaluate re --mode gold --gold {rel(re_gold)} --pred {rel(re_out)} --out {rel(out / f'eval_re_gold_{args.split}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
