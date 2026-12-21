# Research Knowledge Explorer

Point d'entrée documentaire : [docs/GUIDE.md](docs/GUIDE.md).

Socle du bloc données, baselines et ingestion du projet. Le projet utilise Python 3.11 uniquement.

## Prérequis d'exécution

Version courte. Le détail est dans [docs/GUIDE.md](docs/GUIDE.md#prérequis-dexécution).

1. **Installation.** Python 3.11, environnement virtuel, `pip install -r requirements.txt`, puis `pip install -e .`. Les commandes exactes sont dans la section Installation ci-dessous. Entraîner ou évaluer un modèle demande les données préparées, pas GROBID ni OpenAlex. Ingérer un PDF demande en plus GROBID et soit une clé OpenAlex, soit `--no-openalex`.
2. **GROBID.** Image `grobid/grobid:0.9.1-crf`, port `8070`, option `--ulimit core=0`. Lancement : `scripts/run_grobid.ps1` ou `scripts/run_grobid.sh`. Vérification : `GET /api/isalive`. Le nom de l'image est dans `configs/ingestion.yaml`. L'image CRF seulement est un écart avec le plan, dû à l'espace disque ; l'image full se choisit en changeant `grobid_image`.
3. **OpenAlex.** Clé personnelle gratuite dans un `.env` local (`OPENALEX_API_KEY`, modèle `.env.example`), jamais commitée, jamais partagée dans un message. Les 3 documents fournis sont en cache et ne demandent aucune clé. `--no-openalex` permet de continuer, avec des métadonnées et des citations moins complètes.
4. **Que faut-il pour faire quoi.** Charger les paquets existants : aucun service. Entraîner ou évaluer : données seulement. Ingérer un nouveau PDF : GROBID et clé OpenAlex, ou `--no-openalex`.

## Installation

Python 3.11.9 (64-bit) a été installé pour l'utilisateur courant avec l'installeur Windows de python.org. Aucun outil système supplémentaire n'a été installé : `sklearn-crfsuite` et ses dépendances ont utilisé des roues binaires Windows.

Créer l'environnement virtuel avec l'exécutable Python 3.11 :

```powershell
$python311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
& $python311 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

Sous Linux et Kaggle :

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

Le lanceur `py -3.11` ne détectait pas Python 3.11 pendant cette phase. Dès qu'il est corrigé côté système, les commandes peuvent utiliser `py -3.11` à la place du chemin d'installation.

## Outils installés hors du projet

- Python 3.11.9 (64-bit), installé pour l'utilisateur courant avec l'installeur Windows de python.org.
- Aucun compilateur, gestionnaire de paquets système ou autre outil hors projet n'a été installé : `sklearn-crfsuite` a utilisé une roue binaire.

Vérifier la dépendance CRF :

```powershell
.\.venv\Scripts\python.exe -c "import sklearn_crfsuite; print('sklearn_crfsuite import: OK')"
```

## Commandes de référence

Après activation de l'environnement ou avec `.venv\Scripts\python.exe`, les commandes portables sont :

```bash
python -m rke.cli prepare-scierc
python -m rke.cli prepare-scierc --stage canonical
python -m rke.cli prepare-scierc --stage ner
python -m rke.cli prepare-scierc --stage relations
python -m rke.cli prepare-scierc --stage graph
python -m rke.cli prepare-scier
python -m rke.cli prepare-scier --stage canonical
python -m rke.cli prepare-scier --stage ner
python -m rke.cli prepare-scier --stage relations
python -m rke.cli audit-data --corpus scierc
python -m rke.cli audit-data --corpus scier
python -m rke.cli train-crf
python -m rke.cli train-crf --corpus scier
python -m rke.cli train-re
python -m rke.cli train-re --corpus scier
python -m rke.cli freeze --corpus scier
python -m rke.cli predict-baselines --corpus scier --split test
python -m rke.cli predict-baselines --corpus scier --split test_ood
python -m rke.cli evaluate
python -m rke.cli ingest-pdf
```

GROBID tourne dans Docker. L'image est lue dans `configs/ingestion.yaml`. Sous Windows :

```powershell
powershell -File scripts/run_grobid.ps1
python -m rke.cli ingest-pdf --pdf-dir data/pdfs_local
```

Sous Linux :

```bash
bash scripts/run_grobid.sh
python -m rke.cli ingest-pdf --pdf-dir data/pdfs_local
```


## Évaluation commune

La commande commune évalue des fichiers de prédiction sans entraîner de modèle :

```bash
python -m rke.cli evaluate ner --gold data/processed/scierc/v1/ner/dev.jsonl --pred predictions_ner.jsonl --out artifacts/eval_ner_dev
python -m rke.cli evaluate ner --gold data/processed/scierc/v1/ner/dev.jsonl --pred predictions_ner.jsonl --truth full --full-entities data/interim/scierc/dev/entities.jsonl --out artifacts/eval_ner_full_dev
python -m rke.cli evaluate re --mode gold --gold data/processed/scierc/v1/relations/dev.jsonl --pred predictions_re.jsonl --out artifacts/eval_re_dev
python -m rke.cli evaluate re --mode pipeline --gold data/processed/scierc/v1/relations/dev.jsonl --pred-entities predicted_entities.jsonl --pred-relations predicted_relations.jsonl --out artifacts/eval_pipeline_dev
```

`scripts/evaluate.py` est une enveloppe mince de cette même commande. Les formats attendus, schemas et fixtures de vérification sont documentés dans `docs/prediction_format.md`.

La démonstration et les tests se lancent ainsi :

```bash
python -m rke.cli evaluate --demo --config configs/demo.json
python -m pytest
```

Le `Makefile` fournit les mêmes raccourcis sous Linux et Kaggle. Sous PowerShell, `scripts/rke.ps1` est une enveloppe de `python -m rke.cli`.

## Sortie NER SciERC

La commande `python -m rke.cli prepare-scierc --stage ner` écrit les fichiers versionnés de données localement dans `data/processed/scierc/v1/ner/`. Les tokens restent ceux du corpus et ne sont pas retokenisés. Les fichiers BIO ne contiennent jamais `-100` : Amos l'ajoute seulement au moment de l'alignement avec les sous-tokens du modèle.

## Relations et export graphe SciERC

`prepare-scierc --stage relations` écrit toutes les paires ordonnées intra-phrase dans `data/processed/scierc/v1/relations/`, sans sous-échantillonnage. `negative_ratio` et `negative_sampling_seed` sont réservés à l'entraînement de la baseline. `prepare-scierc --stage graph` écrit l'export gold sans `Generic` dans `data/processed/scierc/v1/graph/`; les mappings vers le vocabulaire du graphe sont appliqués uniquement à cette frontière.

## Sorties SciER

`prepare-scier` écrit l'étape canonique dans `data/interim/scier/`, le NER dans `data/processed/scier/v1/ner/` et les paires dans `data/processed/scier/v1/relations/`. Les splits sont `train`, `dev`, `test` et `test_ood`. SciER n'a pas d'étape graphe.

## Contrat de données

Les JSON Schema versionnés se trouvent dans `schemas/`, y compris les schémas de prédiction et les schémas `graph_*_record.json`. Ils sont maintenus à la main : aucune génération depuis Pydantic n'est utilisée. Les fixtures minimales dans `tests/fixtures/` sont validées par les tests.

## Données et secrets

Les données SciERC/SciER, poids, PDF, sorties d'exécution et `.env` sont ignorés par Git. Copier `.env.example` vers `.env` uniquement lorsqu'une phase requiert `OPENALEX_API_KEY`. Les corpus restent hors du dépôt public ; seuls les manifestes de téléchargement sous `data/raw/*/MANIFEST.json` sont suivis.

## Licences des corpus

Le fichier `LICENSE` du dépôt SciER téléchargé indique GPL-3.0. La page officielle SciERC liée dans le manifeste fournit les archives brutes et traitées, sans préciser de licence sur cette page. Les données brutes et traitées restent exclues du dépôt public.
