"""Package a fine-tuned NER + RE run for the app developer.

Usage:
    conda run -n rl python scripts/make_handoff.py --run artifacts/models/dl/scierc/scibert-mlp_seed42

Writes ``handoff/rke_bert_<corpus>_<run>.zip`` with everything needed to run the two
models without this repository's data or notebooks:

    README.md                   how to install, load and call the models
    MODEL_CARD.md               what the models do, labels, scores, known limits
    requirements-inference.txt  Python packages, with the versions the run was made with
    example_predict.py          raw text -> entities and relations, from the command line
    model/                      weights, tokenizers, run_card.json, encoder_config/
    src/rke/                    the package (predictors and the helpers they import)
    configs/datasets/, schemas/ label inventories and the output JSON schemas
    metrics/                    dev predictions and any test evaluation of the run
    SHA256SUMS                  checksums of every file in the archive

Test scores are added to MODEL_CARD.md when ``python -m rke.cli evaluate`` reports
(``metrics.json``) are found under ``artifacts/metrics/dl/<corpus>/<run>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rke.evaluation.ner import evaluate_ner_records  # noqa: E402
from rke.evaluation.relations import evaluate_re_gold_pairs  # noqa: E402

REQUIRED = ("run_card.json", "ner_best.pt", "re_best.pt", "ner_tokenizer", "re_tokenizer")
# Dev F1 of the frozen baselines (docs/results_baselines.md), for the model card.
BASELINE_DEV = {
    "scierc": {"ner": ("CRF", 0.5374507227332457), "re": ("logistic regression", 0.4435564435564435)},
    "scier": {"ner": ("CRF", 0.7799625468164795), "re": ("logistic regression", 0.5498489425981873)},
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt(value: float) -> str:
    return f"{value:.3f}"


def prf_table(rows: dict[str, dict], first: str) -> str:
    lines = [f"| {first} | Precision | Recall | F1 |", "|---|---:|---:|---:|"]
    for label, s in sorted(rows.items()):
        lines.append(f"| {label} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} |")
    return "\n".join(lines)


def best_epoch(history: list[dict]) -> str:
    best = max(history, key=lambda r: r["dev_f1"])
    return f"{best['epoch']} of {len(history)}"


def dev_breakdown(card: dict, pred_dir: Path) -> tuple[dict | None, dict | None]:
    data = ROOT / "data" / "processed" / card["corpus"] / "v1"
    ner = re = None
    ner_pred, re_pred = pred_dir / "ner_dev_predictions.jsonl", pred_dir / "re_gold_dev_predictions.jsonl"
    if ner_pred.is_file() and (data / "ner" / "dev.jsonl").is_file():
        ner, _, _ = evaluate_ner_records(read_jsonl(data / "ner" / "dev.jsonl"), read_jsonl(ner_pred))
    if re_pred.is_file() and (data / "relations" / "dev.jsonl").is_file():
        re, _, _ = evaluate_re_gold_pairs(read_jsonl(data / "relations" / "dev.jsonl"), read_jsonl(re_pred))
    return ner, re


def test_reports(pred_dir: Path) -> list[tuple[Path, dict]]:
    reports = []
    for path in sorted(pred_dir.rglob("metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("metadata", {}).get("split", "").startswith("test"):
            reports.append((path, payload))
    return reports


def model_card(card: dict, run_name: str, ner_dev: dict | None, re_dev: dict | None, tests: list[tuple[Path, dict]]) -> str:
    corpus = card["corpus"]
    ner_types = sorted({label[2:] for label in card["ner"]["label2id"] if label != "O"})
    re_labels = [label for label in card["re"]["label2id"] if label != "no_relation"]
    base = BASELINE_DEV.get(corpus, {})
    out = [
        f"# Model card: {card['model_key']} NER + RE on {corpus.upper()} (`{run_name}`)",
        "",
        "Two fine-tuned models that turn a tokenised sentence into a small knowledge graph:",
        "",
        f"1. **NER**: tags every word with a BIO label and returns entity spans of {len(ner_types)} types.",
        f"2. **RE**: for every ordered pair of entities in a sentence, predicts one of {len(re_labels)} relations or `no_relation`.",
        "",
        "## Architecture",
        "",
        "| | NER | RE |",
        "|---|---|---|",
        f"| Encoder | `{card['encoder']}` | `{card['encoder']}` (separate copy, fine-tuned separately) |",
        "| Input | sentence subtokens | sentence with `[E1] head [/E1]` and `[E2] tail [/E2]` markers |",
        "| Representation | first subtoken of each word | concatenation of the `[E1]` and `[E2]` vectors |",
        f"| Head | `{card['ner']['head']}` | `{card['re']['head']}` |",
        f"| Output | {len(card['ner']['label2id'])} BIO tags | {len(card['re']['label2id'])} classes |",
        "",
        f"Head `linear`: dropout {card.get('head_dropout', 0.1)} + linear layer. "
        f"Head `mlp`: dropout + linear to {card.get('head_hidden', 256)} + GELU + dropout + linear. "
        f"Maximum input length: {card['max_length']} subtokens.",
        "",
        "## Labels",
        "",
        f"Entity types: {', '.join(f'`{t}`' for t in ner_types)}.",
        "",
        f"Relations: {', '.join(f'`{r}`' for r in re_labels)}. The relation goes from the head entity to the tail entity.",
        "`COMPARE` and `CONJUNCTION` are symmetric in the annotation guidelines: the model may return both directions.",
        "",
        "## Training",
        "",
        f"Corpus: {corpus.upper()} train split; model selection on the dev split (best epoch kept). Seed {card['seed']}.",
        "",
        "| | Epochs (best) | Batch | Encoder LR | Head LR | Warmup | Loss weighting |",
        "|---|---|---|---|---|---|---|",
        f"| NER | {best_epoch(card['ner']['history'])} | {card['ner']['batch_size'] * card['ner']['grad_accum']} "
        f"| {card['ner']['lr']} | {card['ner']['head_lr']} | {card['ner']['warmup_ratio']} | none |",
        f"| RE | {best_epoch(card['re']['history'])} | {card['re']['batch_size'] * card['re']['grad_accum']} "
        f"| {card['re']['lr']} | {card['re']['head_lr']} | {card['re']['warmup_ratio']} | {card['re'].get('class_weighting') or 'none'} |",
        "",
        "## Scores",
        "",
        "Strict matching: an entity counts only with the exact span and type; a relation only with both exact entities and the label.",
        "",
        "| Split | Task | Precision | Recall | F1 | Baseline F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    nd, rd = card["ner"]["dev"], card["re"]["dev_strict"]
    out.append(f"| dev | NER | {fmt(nd['precision'])} | {fmt(nd['recall'])} | {fmt(nd['f1'])} | "
               f"{base.get('ner', ('', float('nan')))[0]} {fmt(base.get('ner', ('', float('nan')))[1])} |")
    out.append(f"| dev | RE on gold entities | {fmt(rd['precision'])} | {fmt(rd['recall'])} | {fmt(rd['f1'])} | "
               f"{base.get('re', ('', float('nan')))[0]} {fmt(base.get('re', ('', float('nan')))[1])} |")
    for path, payload in tests:
        m, meta = payload["metrics"], payload["metadata"]
        command = meta.get("command", "")
        if "per_type" in m:
            task, s = "NER", m
        elif "--mode pipeline" in command:
            task, s = "RE pipeline (predicted entities)", m["strict"]
        else:
            task, s = "RE on gold entities", m["strict"]
        out.append(f"| {meta.get('split')} | {task} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} | |")
    if not tests:
        out += ["", "**Test split not evaluated yet.** The dev scores were used to pick the best epoch, so they are slightly optimistic."]
    out += [
        "",
        "\"RE on gold entities\" gives the relation model the correct entities. In the app, entities come from the NER model, "
        "so end-to-end relation quality is lower: NER errors propagate.",
    ]
    if ner_dev:
        out += ["", "### NER per type (dev)", "", prf_table(ner_dev["per_type"], "Type")]
    if re_dev:
        out += ["", "### RE per relation (dev, gold entities)", "", prf_table(re_dev["per_label"], "Relation")]
    out += [
        "",
        "## Known limits",
        "",
        "- Trained on abstracts of AI papers (" + corpus.upper() + "). Other fields and full-text sections (tables, references, "
        "garbled PDF text) are out of domain.",
        "- NER often splits long annotated spans into shorter entities (\"optical flow, shape, motion\" becomes three entities). "
        "Strict scores count these as errors; for a graph they are often usable.",
        "- Relations are only predicted between entities of the same sentence.",
        "- Rare relations (see the per-relation table) have low recall.",
        f"- Sentences longer than {card['max_length']} subtokens are tagged in chunks; a relation whose two entities are further "
        "apart than that is returned as `no_relation`.",
        "",
        "## Scores and thresholds",
        "",
        "Entity `score`: mean probability of the predicted tag over the entity's words. Relation `score`: softmax probability "
        "of the predicted label. The repository's ingestion keeps relations with `score >= 0.5`; raise it for a cleaner graph, "
        "lower it for more recall.",
    ]
    return "\n".join(out) + "\n"


README = """# Research Knowledge Explorer: NER + RE models (`{run_name}`)

Two fine-tuned {encoder} models that extract scientific entities and the relations between them,
sentence by sentence. See `MODEL_CARD.md` for labels, scores and limits.

## Contents

| Path | What |
|---|---|
| `model/` | the trained run: `ner_best.pt`, `re_best.pt` (PyTorch state_dicts), tokenizers, `run_card.json`, `encoder_config/` |
| `src/rke/inference/bert_predictors.py` | **the code to load and call the models** (`BertNerPredictor`, `BertRelationPredictor`) |
| `src/rke/` | the rest of the project package; the predictors only import a few small helpers from it |
| `example_predict.py` | command-line example: raw text in, entities and relations out |
| `schemas/` | JSON schemas of the outputs (`entity_record.json`, `relation_record.json`) |
| `metrics/` | dev predictions and evaluation reports of this run |
| `SHA256SUMS` | checksums; check with `sha256sum -c SHA256SUMS` |

## Install

Python 3.11 or newer.

```bash
pip install -r requirements-inference.txt
```

Install the PyTorch build that matches your hardware first if you need GPU support
(https://pytorch.org/get-started/locally/). Everything works on CPU.

No internet access is needed at run time: the encoder configuration and tokenizers are in `model/`.

## Quick start

```bash
python example_predict.py "We train a convolutional neural network for semantic segmentation and evaluate it on the ISPRS benchmark."
```

From Python (run from this folder, or add `src/` to `PYTHONPATH`):

```python
import sys; sys.path.insert(0, "src")
from rke.inference.bert_predictors import BertNerPredictor, BertRelationPredictor

ner = BertNerPredictor(model_path="model", device="auto")      # "cpu", "cuda" or "auto"
rel = BertRelationPredictor(model_path="model", device="auto")

sentence = {{
    "corpus": "app", "split": "inference", "doc_id": "paper-42", "sentence_id": "0",
    "tokens": ["We", "use", "BERT", "for", "named", "entity", "recognition", "."],
    "text": "We use BERT for named entity recognition.",   # optional, copied into relations as evidence
    "page": 1,                                            # optional
}}
entities = ner.predict([sentence])          # list of entity records, all sentences at once
relations = rel.predict(sentence, entities) # relation records for ONE sentence and ITS entities
```

### Input

One dict per sentence. Required: `corpus`, `split`, `doc_id`, `sentence_id` (any strings; they build the ids)
and `tokens` (list of words). The models were trained on Penn-Treebank-style tokens: punctuation split from words
(`"BERT,"` -> `"BERT"`, `","`). `example_predict.py` has a simple regex tokenizer; the repository's PDF ingestion
uses spaCy (`rke.ingestion.tokenize.tokenize_exact_text`), which also gives character offsets.

Call `ner.predict` with many sentences at once (it batches), then `rel.predict` once per sentence with the
entities of that sentence.

### Output

Entity record (schema `schemas/entity_record.json`):

```json
{{"entity_id": "app/inference/paper-42/0#e0", "text": "BERT", "type": "Method",
 "token_start": 2, "token_end": 3, "score": 0.97, "doc_id": "paper-42", "sentence_id": "0", ...}}
```

`token_end` is exclusive. Relation record (schema `schemas/relation_record.json`):

```json
{{"relation_id": "app/inference/paper-42/0#r0", "head_entity_id": "app/inference/paper-42/0#e0",
 "tail_entity_id": "app/inference/paper-42/0#e1", "label": "USED-FOR", "score": 0.99,
 "evidence_sentence": "We use BERT for named entity recognition.", ...}}
```

Relation records only contain pairs whose best label is not `no_relation`. Filter on `score`
(the project's ingestion uses 0.5). `rel.classify(pairs)` returns (label, score) for arbitrary
pairs, `ner.tag(sentences)` the raw BIO tags and per-word probabilities.

## Performance

Measured on a 4-core CPU: about 30 sentences per second for NER and 20 entity pairs per second for RE.
A sentence with n entities has n x (n - 1) pairs, so RE dominates on entity-dense text: use a GPU
(each model needs about 0.5 GB of GPU memory for inference) or cache results per document.
Each model takes about 440 MB on disk and about 1 GB of RAM once loaded. Load each model once and reuse it.

## Inside the original repository

The same predictors plug into the project's PDF ingestion:

```bash
python -m rke.cli ingest-pdf --pdf paper.pdf \\
    --ner-predictor rke.inference.bert_predictors:BertNerPredictor \\
    --relation-predictor rke.inference.bert_predictors:BertRelationPredictor \\
    --predictor-arg model_path=<path to model/>
```

Built {created} from code version `{code_version}`.
"""


EXAMPLE = '''"""Raw text -> entities and relations with the fine-tuned models.

    python example_predict.py "Some sentences from an abstract." [--device cpu] [--min-score 0.5] [--json]
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from rke.inference.bert_predictors import BertNerPredictor, BertRelationPredictor  # noqa: E402

TOKEN = re.compile(r"\\w+(?:[-'.]\\w+)*|[^\\w\\s]")


def split_sentences(text):
    """Naive splitter: end punctuation followed by a space and a capital letter or digit."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\\s+(?=[A-Z0-9])", text.strip()) if s.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--model", default=str(HERE / "model"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", help="print the raw records")
    args = parser.parse_args()

    ner = BertNerPredictor(model_path=args.model, device=args.device)
    rel = BertRelationPredictor(model_path=args.model, device=args.device)
    sentences = [
        {"corpus": "app", "split": "inference", "doc_id": "input", "sentence_id": str(i),
         "tokens": TOKEN.findall(s), "text": s}
        for i, s in enumerate(split_sentences(args.text))
    ]
    entities = ner.predict(sentences)
    for sentence in sentences:
        ents = [e for e in entities if e["sentence_id"] == sentence["sentence_id"]]
        rels = [r for r in rel.predict(sentence, ents) if r["score"] >= args.min_score]
        if args.json:
            print(json.dumps({"sentence": sentence["text"], "entities": ents, "relations": rels}, ensure_ascii=False))
            continue
        name = {e["entity_id"]: e["text"] for e in ents}
        print(f"\\n{sentence['text']}")
        for e in ents:
            print(f"  [{e['type']}] {e['text']}  ({e['score']:.2f})")
        for r in rels:
            print(f"  {name[r['head_entity_id']]} --{r['label']}--> {name[r['tail_entity_id']]}  ({r['score']:.2f})")


if __name__ == "__main__":
    main()
'''


def code_version() -> str:
    head = ROOT / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref: "):
            return (ROOT / ".git" / ref[5:]).read_text().strip()[:12] + " (plus uncommitted changes if any)"
        return ref[:12]
    except OSError:
        return "unknown"


def requirements() -> str:
    import torch
    import transformers

    return (
        "# Versions the models were trained and tested with. Newer versions should load the same weights.\n"
        f"torch=={torch.__version__.split('+')[0]}\n"
        f"transformers=={transformers.__version__}\n"
        "jsonschema>=4  # only to validate outputs against schemas/\n"
        f"# Python used: {platform.python_version()}\n"
    )


def stage(run_dir: Path, staging: Path) -> list[str]:
    from transformers import AutoConfig

    card = json.loads((run_dir / "run_card.json").read_text(encoding="utf-8"))
    pred_dir = ROOT / "artifacts" / "metrics" / "dl" / card["corpus"] / run_dir.name
    notes = []

    model = staging / "model"
    model.mkdir(parents=True)
    for name in REQUIRED:
        source = run_dir / name
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, model / name)
    if (run_dir / "encoder_config" / "config.json").is_file():
        shutil.copytree(run_dir / "encoder_config", model / "encoder_config")
    else:
        AutoConfig.from_pretrained(card["encoder"]).save_pretrained(model / "encoder_config")

    shutil.copytree(ROOT / "src" / "rke", staging / "src" / "rke", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "schemas", staging / "schemas")
    (staging / "configs" / "datasets").mkdir(parents=True)
    for path in sorted((ROOT / "configs" / "datasets").glob("*")):
        if path.is_file():
            shutil.copy2(path, staging / "configs" / "datasets" / path.name)

    if pred_dir.is_dir():
        shutil.copytree(pred_dir, staging / "metrics", ignore=shutil.ignore_patterns("*.pt"))
    tests = test_reports(pred_dir) if pred_dir.is_dir() else []
    notes.append(f"test reports found: {len(tests)}")

    ner_dev, re_dev = dev_breakdown(card, pred_dir)
    (staging / "MODEL_CARD.md").write_text(model_card(card, run_dir.name, ner_dev, re_dev, tests), encoding="utf-8")
    (staging / "README.md").write_text(
        README.format(run_name=run_dir.name, encoder=card["encoder"], created=datetime.now(UTC).strftime("%Y-%m-%d"), code_version=code_version()),
        encoding="utf-8",
    )
    (staging / "example_predict.py").write_text(EXAMPLE, encoding="utf-8")
    (staging / "requirements-inference.txt").write_text(requirements(), encoding="utf-8")

    files = sorted(p for p in staging.rglob("*") if p.is_file())
    (staging / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(staging).as_posix()}\n" for p in files), encoding="utf-8")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder, e.g. artifacts/models/dl/scierc/scibert-mlp_seed42")
    parser.add_argument("--out", type=Path, help="zip path (default handoff/rke_bert_<corpus>_<run>.zip)")
    parser.add_argument("--keep-folder", action="store_true", help="also keep the unzipped folder next to the zip")
    args = parser.parse_args()

    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    missing = [name for name in REQUIRED if not (run_dir / name).exists()]
    if missing:
        raise SystemExit(f"{run_dir} is missing {missing}.")
    card = json.loads((run_dir / "run_card.json").read_text(encoding="utf-8"))
    if card.get("smoke_test"):
        raise SystemExit("This is a smoke-test run; package a full run.")

    name = f"rke_bert_{card['corpus']}_{run_dir.name}"
    out = args.out or ROOT / "handoff" / f"{name}.zip"
    out = out if out.is_absolute() else ROOT / out
    staging = out.parent / name
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    notes = stage(run_dir, staging)

    with zipfile.ZipFile(out, "w") as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                method = zipfile.ZIP_STORED if path.suffix == ".pt" else zipfile.ZIP_DEFLATED
                archive.write(path, f"{name}/{path.relative_to(staging).as_posix()}", compress_type=method)
    if not args.keep_folder:
        shutil.rmtree(staging)
    print(f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}  {out.stat().st_size / 1e6:.0f} MB  ({'; '.join(notes)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
