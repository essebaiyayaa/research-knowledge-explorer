"""Draw the architecture diagrams used by notebooks/04_finetuning_ner_re.ipynb.

Output: notebooks/figures/dl_*.png. Run from the repository root:

    python scripts/make_dl_diagrams.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "figures"

# Colour roles, shared by every diagram.
STYLE = {
    "model": ("#ece8fb", "#6a4fc9"),    # pretrained / deep learning component
    "head": ("#fde9d6", "#d9822b"),     # classification head: the part we change
    "data": ("#e3f3ea", "#2e8b57"),     # data, inputs and outputs
    "process": ("#eef1f5", "#5b6b82"),  # deterministic processing step
    "loss": ("#fbe4e4", "#c0392b"),     # training objective
    "eval": ("#e4eefb", "#2c64b0"),     # evaluation and selection
}
TEXT = "#1d2433"


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width * 10)
    ax.set_ylim(0, height * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", role="process", dashed=False, title_size=10, body_size=8):
    """Box with its lower-left corner at (x, y)."""
    face, edge = STYLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                facecolor=face, edgecolor=edge, linewidth=1.6,
                                linestyle="--" if dashed else "-"))
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_size, weight="bold", color=TEXT)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_size, color=TEXT, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, weight="bold", color=TEXT)
    return (x, y, w, h)


def frame(ax, x, y, w, h, label, role="model"):
    _, edge = STYLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                facecolor="none", edgecolor=edge, linewidth=1.3, linestyle="--"))
    ax.text(x + 1.2, y + h - 1.6, label, ha="left", va="top", fontsize=9, weight="bold", color=edge)


def arrow(ax, start, end, label="", color="#4a5568", dashed=False, label_offset=(1.0, 0.0), size=8, rad=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=color, linewidth=1.4,
                                 linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=size, color=color, ha="left", va="center", style="italic")


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3] + 0.3)


def bottom(b):
    return (b[0] + b[2] / 2, b[1] - 0.3)


def left(b):
    return (b[0] - 0.3, b[1] + b[3] / 2)


def right(b):
    return (b[0] + b[2] + 0.3, b[1] + b[3] / 2)


def legend(ax, x, y, roles):
    names = {"model": "pretrained encoder", "head": "classification head (modified)", "data": "data / output",
             "process": "processing step", "loss": "training loss", "eval": "evaluation"}
    for i, role in enumerate(roles):
        face, edge = STYLE[role]
        ax.add_patch(FancyBboxPatch((x, y - i * 2.6), 2.2, 1.6, boxstyle="round,pad=0.1,rounding_size=0.4",
                                    facecolor=face, edgecolor=edge, linewidth=1.3))
        ax.text(x + 3.0, y - i * 2.6 + 0.8, names[role], fontsize=8, va="center", color=TEXT)


def token_row(ax, x, y, tokens, colours=None, w=5.2, h=2.4, size=7.5, gap=0.5):
    """Row of small token cells starting at (x, y). Returns the x positions of the cell centres."""
    centres = []
    for i, tok in enumerate(tokens):
        role = colours[i] if colours else "process"
        face, edge = STYLE[role]
        cx = x + i * (w + gap)
        ax.add_patch(FancyBboxPatch((cx, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.3",
                                    facecolor=face, edgecolor=edge, linewidth=1.0))
        ax.text(cx + w / 2, y + h / 2, tok, ha="center", va="center", fontsize=size, color=TEXT, family="monospace")
        centres.append(cx + w / 2)
    return centres


def backprop(ax, loss, targets, x_rail):
    """Dashed red path from the loss box up a rail on the left, with arrows into the trained boxes."""
    colour = STYLE["loss"][1]
    ly = loss[1] + loss[3] / 2
    top_y = max(t[1] + t[3] / 2 for t in targets)
    ax.plot([loss[0] - 0.3, x_rail, x_rail], [ly, ly, top_y], color=colour, linestyle="--", linewidth=1.4)
    for t in targets:
        ty = t[1] + t[3] / 2
        arrow(ax, (x_rail, ty), (t[0] - 0.3, ty), color=colour, dashed=True)
    ax.text(x_rail - 1.5, (ly + top_y) / 2, "backpropagate: update head + encoder", rotation=90, fontsize=8,
            color=colour, va="center", ha="center")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def diagram_pipeline():
    """Two separate models: NER, then RE on the entity pairs, then the graph and the evaluator."""
    fig, ax = canvas(15, 5.6)
    y = 24
    s_ = box(ax, 1, y, 17, 10, "Sentence", "\"We use BERT for\nquestion answering .\"", "data")
    ner = box(ax, 24, y - 2, 24, 14, "Model 1: NER", "encoder + per-token head\n→ one BIO tag per word", "model")
    ent = box(ax, 54, y, 19, 10, "Typed entities", "BERT = Method\nquestion answering = Task", "data")
    pairs = box(ax, 79, y, 17, 10, "Candidate pairs", "every ordered pair\nin the sentence", "process")
    re_ = box(ax, 102, y - 2, 24, 14, "Model 2: RE", "separate encoder + markers\n+ pair head → relation", "model")
    tri = box(ax, 132, y, 16, 10, "Triples", "(BERT, USED-FOR,\nquestion answering)", "data")
    for a, b in ((s_, ner), (ner, ent), (ent, pairs), (pairs, re_), (re_, tri)):
        arrow(ax, right(a), left(b))

    gold = box(ax, 95, 42, 38, 8, "Gold entity pairs (training)", "RE is trained on gold pairs, not on NER output", "data", dashed=True, body_size=7.5)
    arrow(ax, bottom(gold), top(re_), dashed=True, color=STYLE["data"][1])

    ev = box(ax, 28, 3, 94, 9, "Shared evaluator (rke.evaluation)",
             "NER: strict IOB2 span F1   ·   RE on gold entities: strict F1   ·   pipeline: RE on predicted entities (errors compound)", "eval",
             body_size=8)
    arrow(ax, bottom(ner), (ner[0] + ner[2] / 2, ev[1] + ev[3] + 0.3), "dev / test", label_offset=(0.8, 0))
    arrow(ax, bottom(re_), (re_[0] + re_[2] / 2, ev[1] + ev[3] + 0.3), "dev / test", label_offset=(0.8, 0))
    g = box(ax, 128, 3, 20, 9, "Knowledge graph", "nodes = entities\nedges = relations", "data")
    arrow(ax, bottom(tri), top(g))

    ax.text(46, 51, "Two models with the same structure:", ha="center", fontsize=12, weight="bold", color=TEXT)
    ax.text(46, 47, "pretrained encoder + swappable classification head", ha="center", fontsize=12, weight="bold", color=TEXT)
    ax.text(46, 42.5, "The encoders do not share weights: each one is fine-tuned for its own task.",
            ha="center", fontsize=9, color="#4a5568")
    save(fig, "dl_00_two_model_pipeline.png")


def diagram_ner():
    fig, ax = canvas(15, 15)
    X = 8

    ax.text(65, 147, "Model 1: named entity recognition", ha="center", fontsize=13, weight="bold", color=TEXT)
    box(ax, X + 22, 136, 72, 6, "\"We use BERT for question answering .\"   (corpus tokens = words)", role="data", title_size=9)

    tokens = ["[CLS]", "we", "use", "bert", "for", "question", "answer", "##ing", ".", "[SEP]"]
    cx = token_row(ax, X + 3, 125, tokens, w=9.0, gap=0.9)
    arrow(ax, (65, 135.6), (65, 128.0), "WordPiece tokenizer (word_ids keep the word of each subtoken)")

    emb = box(ax, X + 18, 111, 82, 8, "Embeddings", "token + position (+ segment)  →  [T × 768]", "model")
    arrow(ax, (65, 124.6), top(emb))

    frame(ax, X + 12, 63, 94, 41, "Encoder layer  × 12", "model")
    ax.text(X + 104.5, 102.4, "× 6 in DistilBERT", ha="right", va="top", fontsize=8, color=STYLE["model"][1])
    att = box(ax, X + 24, 89, 70, 8, "Multi-head self-attention", "12 heads, both directions  →  [T × 768]", "model")
    n1 = box(ax, X + 24, 82, 70, 3.6, "Add & LayerNorm", role="process", title_size=8.5)
    ffn = box(ax, X + 24, 73, 70, 6, "Feed-forward network", "768 → 3072 → 768", "model")
    n2 = box(ax, X + 24, 66, 70, 3.6, "Add & LayerNorm", role="process", title_size=8.5)
    arrow(ax, bottom(emb), top(att))
    arrow(ax, bottom(att), top(n1))
    arrow(ax, bottom(n1), top(ffn))
    arrow(ax, bottom(ffn), top(n2))

    head = box(ax, X + 14, 42, 90, 17, "Token classification head (modified)",
               "built by build_head(kind, 768, 13):\n"
               "linear:  Dropout → Linear 768 → 13\n"
               "mlp:     Dropout → Linear 768 → 256 → GELU → Dropout → Linear 256 → 13",
               "head", body_size=8.5)
    arrow(ax, bottom(n2), top(head), "one vector per subtoken  [T × 768]", label_offset=(1.0, -1.6))

    tags = ["-100", "O", "O", "B-Meth", "O", "B-Task", "I-Task", "-100", "O", "-100"]
    colours = ["process" if t == "-100" else ("head" if t != "O" else "data") for t in tags]
    token_row(ax, X + 3, 33, tags, colours, w=9.0, gap=0.9)
    arrow(ax, bottom(head), (65, 35.8), "logits  [T × 13]")
    ax.text(X + 3, 30.6, "Training labels sit on the first subtoken of each word; later subtokens and [CLS]/[SEP] get -100 (ignored by the loss).",
            fontsize=7.8, color="#4a5568")

    loss = box(ax, X + 0, 12, 36, 12, "Loss", "cross-entropy vs gold BIO tags,\npositions with -100 ignored", "loss")
    pred = box(ax, X + 42, 12, 40, 12, "Inference", "argmax on the first subtoken\nof each word → repair IOB2", "process")
    out = box(ax, X + 88, 12, 28, 12, "Entities", "bert = Method\nquestion answering\n= Task", "data")
    arrow(ax, (X + 30, 32.6), top(loss))
    arrow(ax, (65, 32.6), top(pred))
    arrow(ax, right(pred), left(out))
    backprop(ax, loss, [head, emb, att, ffn], X - 4)
    ax.text(X + 0, 6, "Output: one BIO tag per corpus word, written in the format of docs/prediction_format.md and scored by rke.evaluation (strict IOB2).",
            fontsize=8, color="#4a5568")
    legend(ax, X + 112, 100, ["model", "head", "process", "data", "loss"])
    save(fig, "dl_01_ner_architecture.png")


def diagram_re():
    fig, ax = canvas(15, 15)
    X = 8
    ax.text(65, 147, "Model 2: relation extraction on an entity pair", ha="center", fontsize=13, weight="bold", color=TEXT)
    box(ax, X + 14, 136, 90, 6, "same sentence + one ordered pair (head = bert, tail = question answering)", role="data", title_size=9)

    tokens = ["[CLS]", "we", "use", "[E1]", "bert", "[/E1]", "for", "[E2]", "question", "answer", "##ing", "[/E2]", ".", "[SEP]"]
    colours = ["head" if t in ("[E1]", "[E2]") else ("model" if t.startswith("[/E") else "process") for t in tokens]
    cx = token_row(ax, X + 1, 125, tokens, colours, w=6.6, gap=0.55, size=7)
    arrow(ax, (65, 135.6), (65, 128.0), "insert entity markers at word level, then WordPiece")

    emb = box(ax, X + 18, 111, 82, 8, "Embeddings", "4 marker tokens added to the vocabulary (embedding matrix + 4 rows)", "model")
    arrow(ax, (65, 124.6), top(emb))

    enc = box(ax, X + 12, 74, 94, 30, "12 encoder layers", "same architecture as the NER encoder\n(attention + feed-forward, × 12)\n\n"
              "a separate copy of the pretrained encoder,\nfine-tuned for relations only\n\noutput  [T × 768]", "model")
    arrow(ax, bottom(emb), top(enc))

    g1 = box(ax, X + 22, 57, 28, 7, "h[E1]", "vector at [E1]   768", "data")
    g2 = box(ax, X + 68, 57, 28, 7, "h[E2]", "vector at [E2]   768", "data")
    arrow(ax, (g1[0] + g1[2] / 2, 73.7), top(g1))
    arrow(ax, (g2[0] + g2[2] / 2, 73.7), top(g2))
    ax.text(65, 60.5, "⊕", fontsize=20, ha="center", va="center", color=TEXT)

    head = box(ax, X + 14, 33, 90, 17, "Pair classification head (modified)",
               "built by build_head(kind, 1536, 8):\n"
               "linear:  Dropout → Linear 1536 → 8\n"
               "mlp:     Dropout → Linear 1536 → 256 → GELU → Dropout → Linear 256 → 8",
               "head", body_size=8.5)
    arrow(ax, (65, 56.6), top(head), "concat  [1536]")

    loss = box(ax, X + 0, 12, 38, 12, "Loss", "cross-entropy vs gold relation\n(optional class weights against\nthe no_relation majority)", "loss")
    pred = box(ax, X + 44, 12, 36, 12, "Inference", "softmax → argmax label,\nmax probability = score", "process")
    out = box(ax, X + 86, 12, 30, 12, "Edge", "bert —USED-FOR→\nquestion answering", "data")
    arrow(ax, (X + 30, 32.6), top(loss))
    arrow(ax, (X + 62, 32.6), top(pred), "logits [8]: 7 relations + no_relation (SciERC)")
    arrow(ax, right(pred), left(out))
    backprop(ax, loss, [head, enc, emb], X - 4)
    ax.text(X + 0, 6, "Pairs longer than MAX_LENGTH keep a window around the markers. Labels: 7 SciERC relations or 9 SciER relations, plus no_relation.",
            fontsize=8, color="#4a5568")
    legend(ax, X + 112, 100, ["model", "head", "process", "data", "loss"])
    save(fig, "dl_02_re_architecture.png")


def diagram_heads():
    fig, ax = canvas(13, 6.4)
    ax.text(65, 61, "Classification heads compared (build_head)", ha="center", fontsize=12, weight="bold", color=TEXT)

    def column(x0, title, layers, params):
        ax.text(x0 + 25, 54, title, ha="center", fontsize=10.5, weight="bold", color=STYLE["head"][1])
        y = 46
        prev = None
        for name, role in layers:
            b = box(ax, x0 + 5, y, 40, 4.4, name, role=role, title_size=8.5)
            if prev:
                arrow(ax, bottom(prev), top(b))
            prev, y = b, y - 7
        ax.text(x0 + 25, 7.5, params, ha="center", fontsize=8.5, color="#4a5568")

    column(5, "linear  (original architecture)",
           [("input  h  (768 for NER, 1536 for RE)", "data"), ("Dropout(p)", "process"), ("Linear → n labels", "head")],
           "parameters: NER 768·13+13 = 10k   ·   RE 1536·8+8 = 12k")
    column(72, "mlp  (extra non-linear layer)",
           [("input  h  (768 for NER, 1536 for RE)", "data"), ("Dropout(p)", "process"), ("Linear → 256", "head"),
            ("GELU", "process"), ("Dropout(p)", "process"), ("Linear → n labels", "head")],
           "parameters: NER ≈ 200k   ·   RE ≈ 395k")
    ax.text(65, 1.5, "The encoder (~110M parameters) is the same for both heads; only the head and its learning rate (head_lr) change.",
            ha="center", fontsize=8.5, color="#4a5568")
    save(fig, "dl_03_head_variants.png")


def diagram_protocol():
    fig, ax = canvas(15.4, 3.4)
    y = 12
    tr = box(ax, 1, y, 20, 10, "train split", "fine-tune encoder + head\nAdamW, warmup, clipping", "data")
    ep = box(ax, 27, y, 20, 10, "after each epoch", "predict dev, score with\nrke.evaluation", "eval")
    best = box(ax, 53, y, 20, 10, "keep best epoch", "checkpoint with the\nhighest dev F1", "process")
    cmp_ = box(ax, 79, y, 22, 10, "compare on dev", "encoders × heads × 3 seeds\nmean ± std F1", "eval")
    frz = box(ax, 107, y, 18, 10, "freeze", "encoder, head,\nhyperparameters", "process")
    te = box(ax, 131, y, 22, 10, "test (once)", "write test predictions,\nthen rke.cli evaluate", "loss")
    for a, b in ((tr, ep), (ep, best), (best, cmp_), (cmp_, frz), (frz, te)):
        arrow(ax, right(a), left(b))
    arrow(ax, (ep[0] + 4, ep[1] - 0.3), (tr[0] + tr[2] - 4, tr[1] - 0.3), "next epoch", rad=-0.5, label_offset=(-6, -5.5))
    ax.text(77, 29, "Training and selection protocol: the test split is never used to choose a model",
            ha="center", fontsize=11, weight="bold", color=TEXT)
    save(fig, "dl_04_training_protocol.png")


def main():
    diagram_pipeline()
    diagram_ner()
    diagram_re()
    diagram_heads()
    diagram_protocol()


if __name__ == "__main__":
    main()
