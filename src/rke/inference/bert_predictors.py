"""Fine-tuned BERT-family predictors for NER and relation extraction.

The models are trained in ``notebooks/04_finetuning_ner_re.ipynb``. A run folder
(``artifacts/models/dl/<corpus>/<run>/``) holds everything needed to rebuild them:

    run_card.json        encoder name, head type, label maps, training settings, dev scores
    ner_best.pt          NER weights (state_dict of TokenClassifier)
    re_best.pt           RE weights (state_dict of PairClassifier)
    ner_tokenizer/       tokenizer used by the NER model
    re_tokenizer/        same tokenizer plus the four entity markers
    encoder_config/      optional: config.json of the encoder, for loading without internet

Both predictors take the same ``model_path`` (the run folder), so they plug into
``ingest-pdf`` with a single ``--predictor-arg``:

    python -m rke.cli ingest-pdf --pdf paper.pdf \\
        --ner-predictor rke.inference.bert_predictors:BertNerPredictor \\
        --relation-predictor rke.inference.bert_predictors:BertRelationPredictor \\
        --predictor-arg model_path=artifacts/models/dl/scierc/<run>

They can also be used directly from Python, see ``BertNerPredictor`` and
``BertRelationPredictor``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from rke.baselines.candidates import candidate_pairs_from_entities
from rke.evaluation.ner import decode_iob2_strict
from rke.ids import build_entity_id, build_example_id, build_relation_id
from rke.inference.predictors import EntityRecord, NerPredictor, RelationPredictor, RelationRecord, SentenceRecord

MARKERS = ("[E1]", "[/E1]", "[E2]", "[/E2]")


# --------------------------------------------------------------------------- model code
# Shared with the training notebook: the notebook imports these definitions, so the
# trained weights and the predictors always describe the same architecture.


def build_head(kind: str, in_dim: int, num_labels: int, dropout: float = 0.1, hidden: int = 256) -> nn.Module:
    """Classification head applied to each input vector: [..., in_dim] -> [..., num_labels]."""

    if kind == "linear":
        # Original architecture: dropout then one linear layer.
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, num_labels))
    if kind == "mlp":
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )
    raise ValueError(f"Unknown head: {kind}")


def _make_encoder(encoder_name: str, pretrained: bool) -> nn.Module:
    """Pretrained weights for training; only the architecture when weights are loaded afterwards."""

    if pretrained:
        return AutoModel.from_pretrained(encoder_name)
    return AutoModel.from_config(AutoConfig.from_pretrained(encoder_name))


class TokenClassifier(nn.Module):
    """Encoder + head on every subtoken. The label of a word is read on its first subtoken."""

    def __init__(
        self,
        encoder_name: str,
        num_labels: int,
        head: str = "linear",
        dropout: float = 0.1,
        hidden: int = 256,
        *,
        pretrained: bool = True,
    ):
        super().__init__()
        self.encoder = _make_encoder(encoder_name, pretrained)
        self.num_labels = num_labels
        self.head = build_head(head, self.encoder.config.hidden_size, num_labels, dropout, hidden)

    def forward(self, input_ids, attention_mask, labels=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, self.num_labels), labels.view(-1), ignore_index=-100)
        return loss, logits


class PairClassifier(nn.Module):
    """Encoder + head on the concatenated [E1] and [E2] marker vectors."""

    def __init__(
        self,
        encoder_name: str,
        num_labels: int,
        vocab_size: int,
        head: str = "linear",
        dropout: float = 0.1,
        hidden: int = 256,
        class_weights: torch.Tensor | None = None,
        *,
        pretrained: bool = True,
    ):
        super().__init__()
        self.encoder = _make_encoder(encoder_name, pretrained)
        # mean_resizing only matters for fresh marker embeddings; loaded weights replace them anyway.
        self.encoder.resize_token_embeddings(vocab_size, mean_resizing=pretrained)
        self.head = build_head(head, 2 * self.encoder.config.hidden_size, num_labels, dropout, hidden)
        self.register_buffer("class_weights", class_weights if class_weights is not None else torch.ones(num_labels))

    def forward(self, input_ids, attention_mask, e1_pos, e2_pos, labels=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        rows = torch.arange(hidden.size(0), device=hidden.device)
        pair = torch.cat([hidden[rows, e1_pos], hidden[rows, e2_pos]], dim=-1)
        logits = self.head(pair)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels, weight=self.class_weights)
        return loss, logits


def pad_batch(features: Sequence[Mapping[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    """Pad input_ids (and labels when present) to the longest sequence of the batch."""

    width = max(len(f["input_ids"]) for f in features)
    batch: dict[str, torch.Tensor] = {
        "input_ids": torch.tensor([f["input_ids"] + [pad_id] * (width - len(f["input_ids"])) for f in features]),
        "attention_mask": torch.tensor([[1] * len(f["input_ids"]) + [0] * (width - len(f["input_ids"])) for f in features]),
    }
    if "labels" in features[0]:
        first = features[0]["labels"]
        if isinstance(first, list):
            batch["labels"] = torch.tensor([f["labels"] + [-100] * (width - len(f["labels"])) for f in features])
        else:
            batch["labels"] = torch.tensor([f["labels"] for f in features])
    for key in ("e1_pos", "e2_pos"):
        if key in features[0]:
            batch[key] = torch.tensor([f[key] for f in features])
    return batch


def repair_iob2(tags: Sequence[str]) -> list[str]:
    """Turn an I-X that does not follow B-X or I-X into B-X, so the strict decoder keeps the span."""

    fixed, previous = [], "O"
    for tag in tags:
        if tag.startswith("I-") and previous[2:] != tag[2:]:
            tag = "B-" + tag[2:]
        fixed.append(tag)
        previous = tag
    return fixed


def insert_markers(tokens: Sequence[str], head: Mapping[str, Any], tail: Mapping[str, Any]) -> list[str]:
    """Wrap the head entity in [E1] ... [/E1] and the tail entity in [E2] ... [/E2]."""

    words: list[str] = []
    for i, token in enumerate(tokens):
        if head["token_start"] == i:
            words.append("[E1]")
        if tail["token_start"] == i:
            words.append("[E2]")
        words.append(token)
        if tail["token_end"] == i + 1:
            words.append("[/E2]")
        if head["token_end"] == i + 1:
            words.append("[/E1]")
    return words


def encode_pair(tokenizer, pair: Mapping[str, Any], max_length: int, marker_ids: Mapping[str, int]) -> dict[str, Any] | None:
    """Marked subtoken ids of a pair. Long inputs keep a window around the markers.

    Returns None when both entities do not fit in ``max_length``: such a pair is
    predicted ``no_relation``.
    """

    words = insert_markers(pair["tokens"], pair["head"], pair["tail"])
    ids = tokenizer(words, is_split_into_words=True, add_special_tokens=False)["input_ids"]
    budget = max_length - 2
    if len(ids) > budget:
        positions = [k for k, t in enumerate(ids) if t in marker_ids.values()]
        lo, hi = min(positions), max(positions)
        if hi - lo + 1 <= budget:
            start = max(0, min(lo - (budget - (hi - lo + 1)) // 2, len(ids) - budget))
        else:
            start = lo
        ids = ids[start : start + budget]
    ids = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
    if marker_ids["[E1]"] not in ids or marker_ids["[E2]"] not in ids:
        return None
    return {"input_ids": ids, "e1_pos": ids.index(marker_ids["[E1]"]), "e2_pos": ids.index(marker_ids["[E2]"])}


# --------------------------------------------------------------------------- loading


def resolve_device(device: str | None) -> torch.device:
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_run_card(model_path: str | Path) -> tuple[Path, dict[str, Any]]:
    if model_path in (None, ""):
        raise ValueError("model_path is required: the run folder written by notebooks/04_finetuning_ner_re.ipynb.")
    run_dir = Path(model_path)
    card_path = run_dir / "run_card.json"
    if not card_path.is_file():
        raise FileNotFoundError(f"No run_card.json in {run_dir}.")
    return run_dir, json.loads(card_path.read_text(encoding="utf-8"))


def _encoder_source(run_dir: Path, card: Mapping[str, Any]) -> str:
    """Local encoder config when present (offline use), otherwise the Hub name."""

    local = run_dir / "encoder_config"
    return str(local) if (local / "config.json").is_file() else str(card["encoder"])


def _load_weights(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


# --------------------------------------------------------------------------- NER


class BertNerPredictor(NerPredictor):
    """Entities from the fine-tuned token classifier of a run folder.

    >>> ner = BertNerPredictor(model_path="artifacts/models/dl/scierc/<run>")
    >>> ner.predict([{"corpus": "demo", "split": "app", "doc_id": "d1", "sentence_id": "0",
    ...               "tokens": ["We", "use", "BERT", "for", "parsing", "."]}])

    Each entity carries ``score``: the mean, over its words, of the probability of the
    predicted tag. Sentences longer than ``max_length`` subtokens are split into
    consecutive chunks of whole words.
    """

    def __init__(self, model_path: str | Path | None = None, device: str | None = "auto", batch_size: int | str = 32, **_kwargs: Any):
        self.run_dir, self.card = load_run_card(model_path)
        cfg = self.card["ner"]
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.max_length = int(self.card["max_length"])
        self.repair = bool(cfg.get("repair_iob2", True))
        self.label2id = dict(cfg["label2id"])
        self.id2label = {i: label for label, i in self.label2id.items()}
        self.entity_types = sorted({label[2:] for label in self.label2id if label != "O"})
        self.tokenizer = AutoTokenizer.from_pretrained(self.run_dir / "ner_tokenizer")
        model = TokenClassifier(
            _encoder_source(self.run_dir, self.card),
            len(self.label2id),
            cfg["head"],
            float(self.card.get("head_dropout", 0.1)),
            int(self.card.get("head_hidden", 256)),
            pretrained=False,
        )
        self.model = _load_weights(model, self.run_dir / "ner_best.pt", self.device)
        self.model_name = f"{self.card['model_key']}-ner"
        self.model_version = self.run_dir.name
        self.seed = int(self.card.get("seed", 0))

    def _word_chunks(self, tokens: Sequence[str]) -> list[tuple[int, int]]:
        counts = [0] * len(tokens)
        for w in self.tokenizer(list(tokens), is_split_into_words=True, add_special_tokens=False).word_ids():
            if w is not None:
                counts[w] += 1
        budget = self.max_length - 2
        chunks, start, used = [], 0, 0
        for i, count in enumerate(counts):
            count = max(count, 1)
            if used + count > budget and i > start:
                chunks.append((start, i))
                start, used = i, 0
            used += count
        chunks.append((start, len(tokens)))
        return chunks

    @torch.inference_mode()
    def tag(self, sentences: Sequence[SentenceRecord]) -> list[tuple[list[str], list[float]]]:
        """BIO tag and probability of that tag for every word of every sentence."""

        results = [(["O"] * len(s["tokens"]), [1.0] * len(s["tokens"])) for s in sentences]
        items = []
        for index, sentence in enumerate(sentences):
            tokens = list(sentence["tokens"])
            if not tokens:
                continue
            for start, end in self._word_chunks(tokens):
                enc = self.tokenizer(tokens[start:end], is_split_into_words=True, truncation=True, max_length=self.max_length)
                items.append((index, start, enc["input_ids"], enc.word_ids()))
        items.sort(key=lambda item: len(item[2]))
        for k in range(0, len(items), self.batch_size):
            chunk = items[k : k + self.batch_size]
            batch = pad_batch([{"input_ids": ids} for _, _, ids, _ in chunk], self.tokenizer.pad_token_id)
            _, logits = self.model(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device))
            probs = logits.float().softmax(-1).cpu()
            for row, (index, offset, _ids, word_ids) in enumerate(chunk):
                tags, scores = results[index]
                seen: set[int] = set()
                for pos, w in enumerate(word_ids):
                    if w is None or w in seen:
                        continue
                    seen.add(w)
                    score, label = probs[row, pos].max(-1)
                    tags[offset + w], scores[offset + w] = self.id2label[int(label)], float(score)
        if self.repair:
            results = [(repair_iob2(tags), scores) for tags, scores in results]
        return results

    def _spans(self, tags: list[str], scores: list[float]) -> list[dict[str, Any]]:
        spans, _invalid = decode_iob2_strict(tags)
        return [
            {**span, "score": sum(scores[span["token_start"] : span["token_end"]]) / (span["token_end"] - span["token_start"])}
            for span in spans
        ]

    def predict_rows(self, sentences: Sequence[SentenceRecord]) -> list[dict[str, Any]]:
        """One ``ner_prediction`` row per sentence (docs/prediction_format.md), for ``rke.cli evaluate``."""

        rows = []
        for sentence, (tags, scores) in zip(sentences, self.tag(sentences)):
            rows.append(
                {
                    "example_id": build_example_id(sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"]),
                    "bio_tags": tags,
                    "entities": self._spans(tags, scores),
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "seed": self.seed,
                }
            )
        return rows

    def predict(self, sentences: Sequence[SentenceRecord]) -> list[EntityRecord]:
        outputs: list[EntityRecord] = []
        for sentence, (tags, scores) in zip(sentences, self.tag(sentences)):
            tokens = list(sentence["tokens"])
            for index, span in enumerate(self._spans(tags, scores)):
                start, end = span["token_start"], span["token_end"]
                outputs.append(
                    {
                        "schema_version": "1.0",
                        "entity_id": build_entity_id(sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], index),
                        "canonical_id": None,
                        "doc_id": sentence["doc_id"],
                        "source_doc_id": sentence.get("source_doc_id"),
                        "sentence_id": sentence["sentence_id"],
                        "text": " ".join(tokens[start:end]),
                        "type": span["type"],
                        "token_start": start,
                        "token_end": end,
                        "char_start": None,
                        "char_end": None,
                        "score": span["score"],
                        "model_name": self.model_name,
                        "model_version": self.model_version,
                        "is_gold": False,
                    }
                )
        return outputs


# --------------------------------------------------------------------------- RE


class BertRelationPredictor(RelationPredictor):
    """Relations from the fine-tuned pair classifier of a run folder.

    ``predict(sentence, entities)`` scores every ordered pair of distinct entities of the
    sentence (the same candidate policy as the baselines) and returns the pairs whose best
    label is not ``no_relation``. ``score`` is the softmax probability of that label; the
    ingestion pipeline drops relations under its ``relation_min_score`` (0.5 by default).
    """

    def __init__(self, model_path: str | Path | None = None, device: str | None = "auto", batch_size: int | str = 64, **_kwargs: Any):
        self.run_dir, self.card = load_run_card(model_path)
        cfg = self.card["re"]
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.max_length = int(self.card["max_length"])
        self.label2id = dict(cfg["label2id"])
        self.id2label = {i: label for label, i in self.label2id.items()}
        self.tokenizer = AutoTokenizer.from_pretrained(self.run_dir / "re_tokenizer")
        self.marker_ids = {m: self.tokenizer.convert_tokens_to_ids(m) for m in cfg.get("markers", MARKERS)}
        if any(i == self.tokenizer.unk_token_id for i in self.marker_ids.values()):
            raise ValueError(f"{self.run_dir / 're_tokenizer'} does not contain the entity markers {list(self.marker_ids)}.")
        model = PairClassifier(
            _encoder_source(self.run_dir, self.card),
            len(self.label2id),
            len(self.tokenizer),
            cfg["head"],
            float(self.card.get("head_dropout", 0.1)),
            int(self.card.get("head_hidden", 256)),
            pretrained=False,
        )
        self.model = _load_weights(model, self.run_dir / "re_best.pt", self.device)
        self.model_name = f"{self.card['model_key']}-re"
        self.model_version = self.run_dir.name
        self.seed = int(self.card.get("seed", 0))

    @torch.inference_mode()
    def classify(self, pairs: Sequence[Mapping[str, Any]]) -> list[tuple[str, float]]:
        """(label, probability) for each pair. A pair that does not fit is ("no_relation", 1.0)."""

        results: list[tuple[str, float]] = [("no_relation", 1.0)] * len(pairs)
        encoded = [encode_pair(self.tokenizer, pair, self.max_length, self.marker_ids) for pair in pairs]
        reachable = sorted((i for i, e in enumerate(encoded) if e is not None), key=lambda i: len(encoded[i]["input_ids"]))
        for k in range(0, len(reachable), self.batch_size):
            idx = reachable[k : k + self.batch_size]
            batch = pad_batch([encoded[i] for i in idx], self.tokenizer.pad_token_id)
            _, logits = self.model(**{key: value.to(self.device) for key, value in batch.items()})
            score, label = logits.float().softmax(-1).max(-1)
            for i, lab, sc in zip(idx, label.tolist(), score.tolist()):
                results[i] = (self.id2label[lab], float(sc))
        return results

    def predict_pairs(self, pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """One ``re_pair_prediction`` row per pair (docs/prediction_format.md), for ``rke.cli evaluate``."""

        return [
            {
                "pair_id": pair["pair_id"],
                "label": label,
                "score": score,
                "model_name": self.model_name,
                "model_version": self.model_version,
                "seed": self.seed,
            }
            for pair, (label, score) in zip(pairs, self.classify(pairs))
        ]

    def predict(self, sentence: SentenceRecord, entities: Sequence[EntityRecord]) -> list[RelationRecord]:
        pairs = candidate_pairs_from_entities(sentence, entities)
        results: list[RelationRecord] = []
        for pair, (label, score) in zip(pairs, self.classify(pairs)):
            if label == "no_relation":
                continue
            results.append(
                {
                    "schema_version": "1.0",
                    "relation_id": build_relation_id(sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], len(results)),
                    "head_entity_id": pair["head"]["entity_id"],
                    "tail_entity_id": pair["tail"]["entity_id"],
                    "label": label,
                    "score": score,
                    "evidence_sentence": str(sentence.get("text") or " ".join(sentence["tokens"])),
                    "page": sentence.get("page"),
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "is_gold": False,
                }
            )
        return results
