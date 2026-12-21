# Sources des figures

Les figures 01 à 07 sont produites par `scripts/make_figures.py`. Les fichiers ci-dessous sont ceux lus pour tracer chaque figure.

## `00_flux_bout_en_bout.png`

Schéma du flux décrit dans `docs/GUIDE.md`. Les étapes, modules, commandes et sorties viennent de ce guide, du `README.md` et de `src/rke/cli.py`.


## `01_corpus_size_by_split.png`

- `artifacts/data_audit_scierc.json`
- `artifacts/data_audit_scier.json`
- `data/processed/scierc/v1/ner/stats.json`
- `data/processed/scier/v1/ner/stats.json`
- `data/processed/scierc/v1/graph/MANIFEST.json`
- `data/processed/scier/v1/relations/MANIFEST.json`

## `02_train_type_distribution.png`

- `data/processed/scierc/v1/ner/stats.json`
- `data/processed/scier/v1/ner/stats.json`
- `data/processed/scierc/v1/relations/stats.json`
- `data/processed/scier/v1/relations/stats.json`

## `03_train_sentence_length.png`

- `data/processed/scierc/v1/ner/train.jsonl`
- `data/processed/scier/v1/ner/train.jsonl`

## `04_baseline_scores.png`

- `artifacts/metrics/baselines/crf_test_flat/metrics.json`
- `artifacts/metrics/baselines/lr_gold_test_11/metrics.json`
- `artifacts/metrics/baselines_scier/crf_test_flat/metrics.json`
- `artifacts/metrics/baselines_scier/lr_gold_test_11/metrics.json`

## `05_recall_by_distance.png`

- `docs/error_analysis_baselines.md`

## `06_resolution_strata.png`

- `docs/resolution_report.md`

## `07_ingestion_filter_counts.png`

- `data/processed/ingestion/v1/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/MANIFEST.json`
- `data/processed/ingestion/v1/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/sentences.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/entities.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/entities_filtered.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/entities_garbled.jsonl`
- `data/processed/ingestion/v1/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/entities.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/relations.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/relations_below_threshold.jsonl`
- `data/interim/ingestion/bff0c22fe9dbcc35e3181c6b32c4e6750c2cbe022981dac8078b0fb170dda7c3/relations_filtered.jsonl`
- `data/processed/ingestion/v1/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/MANIFEST.json`
- `data/processed/ingestion/v1/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/sentences.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/entities.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/entities_filtered.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/entities_garbled.jsonl`
- `data/processed/ingestion/v1/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/entities.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/relations.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/relations_below_threshold.jsonl`
- `data/interim/ingestion/f907fa3b0e3fe2bd84442e00764773b5da9db376408cf070d478742de1874a80/relations_filtered.jsonl`
- `data/processed/ingestion/v1/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/MANIFEST.json`
- `data/processed/ingestion/v1/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/sentences.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/entities.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/entities_filtered.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/entities_garbled.jsonl`
- `data/processed/ingestion/v1/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/entities.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/relations.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/relations_below_threshold.jsonl`
- `data/interim/ingestion/3a601319bde641d3db143b40b4137d57f276a349ce8c47a63bf4219b10acdd14/relations_filtered.jsonl`
