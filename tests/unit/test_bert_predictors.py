"""BERT predictors: loading a run folder and output contract, with a tiny random model and no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from rke.inference.bert_predictors import (  # noqa: E402
    MARKERS,
    BertNerPredictor,
    BertRelationPredictor,
    PairClassifier,
    TokenClassifier,
    insert_markers,
    repair_iob2,
)
from rke.inference.loading import load_ner_predictor, load_relation_predictor  # noqa: E402
from rke.inference.validation import validate_external_ner_output, validate_external_relation_output  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WORDS = ["we", "use", "a", "neural", "parser", "for", "translation", "on", "the", "treebank", "."]
NER_LABELS = ["O", "B-Method", "I-Method", "B-Task", "I-Task"]
RE_LABELS = ["no_relation", "USED-FOR", "CONJUNCTION"]


def make_run(tmp_path: Path, head: str = "linear", max_length: int = 32) -> Path:
    """Run folder laid out like the notebook's, with a 2-layer random BERT."""

    run = tmp_path / f"tiny-{head}_seed1"
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n", encoding="utf-8")
    ner_tok = transformers.BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    ner_tok.save_pretrained(run / "ner_tokenizer")
    re_tok = transformers.BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    re_tok.add_tokens(list(MARKERS), special_tokens=True)
    re_tok.save_pretrained(run / "re_tokenizer")
    config = transformers.BertConfig(
        vocab_size=ner_tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64
    )
    config.save_pretrained(run / "encoder_config")
    card = {
        "corpus": "scierc",
        "model_key": "tiny",
        "encoder": "not-on-the-hub/tiny",  # forces the local encoder_config
        "seed": 1,
        "max_length": max_length,
        "head_dropout": 0.1,
        "head_hidden": 16,
        "ner": {"head": head, "repair_iob2": True, "label2id": {label: i for i, label in enumerate(NER_LABELS)}},
        "re": {"head": head, "markers": list(MARKERS), "label2id": {label: i for i, label in enumerate(RE_LABELS)}},
    }
    torch.manual_seed(0)
    ner = TokenClassifier(str(run / "encoder_config"), len(NER_LABELS), head, 0.1, 16, pretrained=False)
    re = PairClassifier(str(run / "encoder_config"), len(RE_LABELS), len(re_tok), head, 0.1, 16, pretrained=False)
    torch.save(ner.state_dict(), run / "ner_best.pt")
    torch.save(re.state_dict(), run / "re_best.pt")
    (run / "run_card.json").write_text(json.dumps(card), encoding="utf-8")
    return run


def sentence(sentence_id: str, words: list[str]) -> dict:
    text = " ".join(words)
    return {
        "schema_version": "1.0",
        "corpus": "ingestion",
        "split": "inference",
        "doc_id": "doc1",
        "source_doc_id": None,
        "sentence_id": sentence_id,
        "tokens": words,
        "text": text,
        "page": 2,
    }


def test_repair_iob2_and_markers() -> None:
    assert repair_iob2(["O", "I-Task", "I-Task", "B-Method", "I-Task"]) == ["O", "B-Task", "I-Task", "B-Method", "B-Task"]
    head = {"token_start": 0, "token_end": 1}
    tail = {"token_start": 2, "token_end": 4}
    assert insert_markers(["a", "b", "c", "d"], head, tail) == ["[E1]", "a", "[/E1]", "b", "[E2]", "c", "d", "[/E2]"]


@pytest.mark.parametrize("head", ["linear", "mlp"])
def test_predictors_follow_the_ingestion_contract(tmp_path: Path, head: str) -> None:
    run = make_run(tmp_path, head)
    args = {"model_path": str(run), "device": "cpu", "batch_size": "2"}
    ner = load_ner_predictor("rke.inference.bert_predictors:BertNerPredictor", args, project=ROOT)
    rel = load_relation_predictor("rke.inference.bert_predictors:BertRelationPredictor", args, project=ROOT)
    assert isinstance(ner, BertNerPredictor) and isinstance(rel, BertRelationPredictor)
    assert (ner.model_name, ner.model_version) == ("tiny-ner", run.name)

    sentences = [sentence("0", WORDS), sentence("1", WORDS[:4]), sentence("2", [])]
    entities = validate_external_ner_output(ROOT, sentences, ner.predict(sentences))
    rows = ner.predict_rows(sentences)
    assert [len(r["bio_tags"]) for r in rows] == [len(WORDS), 4, 0]
    assert all(0.0 <= e["score"] <= 1.0 for e in entities)

    # Relations on hand-made entities, so the test does not depend on what the random NER predicts.
    first = sentences[0]
    ents = [
        {"entity_id": f"ingestion/inference/doc1/0#e{i}", "text": WORDS[s], "type": t, "token_start": s, "token_end": s + 1}
        for i, (s, t) in enumerate([(4, "Method"), (6, "Task"), (9, "Material")])
    ]
    pairs_scored = rel.classify(
        [{"tokens": WORDS, "head": ents[0], "tail": ents[1]}, {"tokens": WORDS, "head": ents[1], "tail": ents[2]}]
    )
    assert all(label in RE_LABELS and 0.0 <= score <= 1.0 for label, score in pairs_scored)
    relations = validate_external_relation_output(ROOT, first, ents, rel.predict(first, ents))
    assert all(r["label"] != "no_relation" and r["page"] == 2 for r in relations)


def test_long_sentences_are_chunked(tmp_path: Path) -> None:
    run = make_run(tmp_path, max_length=8)
    ner = BertNerPredictor(model_path=run, device="cpu")
    words = WORDS * 3
    assert len(ner._word_chunks(words)) > 1
    (tags, scores), = ner.tag([sentence("0", words)])
    assert len(tags) == len(words) and len(scores) == len(words)


def test_pairs_outside_the_window_are_no_relation(tmp_path: Path) -> None:
    run = make_run(tmp_path, max_length=8)
    rel = BertRelationPredictor(model_path=run, device="cpu")
    words = WORDS * 2
    far = {"tokens": words, "head": {"token_start": 0, "token_end": 1}, "tail": {"token_start": 20, "token_end": 21}}
    assert rel.classify([far]) == [("no_relation", 1.0)]


def test_missing_run_folder_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BertNerPredictor(model_path=tmp_path / "nothing", device="cpu")
    with pytest.raises(ValueError):
        BertRelationPredictor(device="cpu")
