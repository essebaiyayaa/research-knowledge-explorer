# Guide du dépôt

Ce fichier est le point d'entrée. Il décrit le flux de bout en bout, l'arborescence, les prérequis d'exécution, le parcours selon le rôle, le journal des étapes et un glossaire court.

Les commandes se lancent depuis la racine du dépôt, avec l'environnement virtuel. Les chiffres cités plus bas sont copiés des `metrics.json`, des manifestes ou des rapports déjà écrits. Aucun chiffre n'est arrondi.

## Flux de bout en bout

![Flux de bout en bout](figures/00_flux_bout_en_bout.png)

```mermaid
flowchart TD
  rawC["Corpus SciERC<br/>data/raw/scierc/"]
  rawE["Corpus SciER<br/>data/raw/scier/"]
  prepC["Préparation SciERC<br/>module rke.data<br/>CLI prepare-scierc<br/>sortie data/interim/scierc/ et data/processed/scierc/v1/"]
  prepE["Préparation SciER<br/>module rke.data<br/>CLI prepare-scier<br/>sortie data/interim/scier/ et data/processed/scier/v1/"]
  audit["Audit<br/>module rke.data.audit<br/>CLI audit-data<br/>sortie artifacts/data_audit_scierc.json et data_audit_scier.json"]
  train["Baselines, modèles entraînés<br/>module rke.baselines<br/>CLI train-crf et train-re<br/>sortie artifacts/models/"]
  pred["Prédictions baselines<br/>module rke.baselines<br/>CLI predict-baselines<br/>sortie artifacts/metrics/baselines et baselines_scier"]
  eval["Évaluation commune<br/>module rke.evaluation<br/>CLI evaluate<br/>sortie metrics.json"]
  pdf["PDF locaux<br/>data/pdfs_local/"]
  grobid["GROBID<br/>module rke.ingestion.grobid<br/>CLI scripts/run_grobid.ps1 ou run_grobid.sh<br/>sortie data/interim/ingestion/tei/"]
  sent["Phrases et sections<br/>module rke.ingestion.tei_parser<br/>CLI ingest-pdf<br/>sortie sentences.jsonl"]
  ner["NER et RE<br/>NerPredictor et RelationPredictor<br/>prédicteurs provisoires, remplaçables<br/>CLI ingest-pdf<br/>sortie entities.jsonl et relations.jsonl"]
  oa["OpenAlex<br/>module rke.ingestion.openalex<br/>CLI ingest-pdf<br/>sortie openalex_resolution.json et cache openalex/"]
  filt["Filtrage et résolution<br/>filtering et resolution<br/>CLI ingest-pdf<br/>sortie entities_filtered.jsonl, relations_filtered.jsonl, resolved_mentions.jsonl"]
  pkg["Paquet pour le graphe<br/>module rke.ingestion.package<br/>CLI ingest-pdf<br/>sortie data/processed/ingestion/v1/doc_id/"]
  graphC["Export gold SciERC<br/>module rke.data.graph<br/>CLI prepare-scierc stage graph<br/>sortie data/processed/scierc/v1/graph/"]

  rawC --> prepC --> audit
  rawE --> prepE --> audit
  prepC --> train --> pred --> eval
  prepE --> train
  prepC --> graphC
  pdf --> grobid --> sent --> ner --> oa --> filt --> pkg
  train -->|"prédicteurs provisoires, remplaçables via NerPredictor et RelationPredictor"| ner
```

Commandes exactes de chaque étape :

| Étape | Module | Commande | Sortie |
|---|---|---|---|
| Préparation SciERC | `rke.data` | `python -m rke.cli prepare-scierc --stage canonical`, puis `ner`, `relations`, `graph` | `data/interim/scierc/`, `data/processed/scierc/v1/` |
| Préparation SciER | `rke.data` | `python -m rke.cli prepare-scier --stage canonical`, puis `ner`, `relations` | `data/interim/scier/`, `data/processed/scier/v1/` |
| Audit | `rke.data.audit` | `python -m rke.cli audit-data --corpus scierc` ou `scier` | `artifacts/data_audit_*.json` |
| Baselines | `rke.baselines` | `python -m rke.cli train-crf` et `train-re` | `artifacts/models/` |
| Prédictions | `rke.baselines` | `python -m rke.cli predict-baselines` | `artifacts/metrics/baselines*/` |
| Évaluation | `rke.evaluation` | `python -m rke.cli evaluate` | `metrics.json` |
| GROBID | `rke.ingestion.grobid` | `scripts/run_grobid.ps1` ou `scripts/run_grobid.sh` | `data/interim/ingestion/tei/` |
| Ingestion PDF | `rke.ingestion` | `python -m rke.cli ingest-pdf` | `data/processed/ingestion/v1/<doc_id>/` |

SciER s'arrête aux étapes `canonical`, `ner` et `relations`. Seul SciERC alimente l'export gold du graphe. L'export gold SciERC (`data/processed/scierc/v1/graph/`) et le paquet d'ingestion (`data/processed/ingestion/v1/<doc_id>/`) sont deux sorties séparées destinées au membre graphe. Les paquets PDF ajoutent personnes, organisations, citations et mentions. Les baselines fournissent les prédicteurs provisoires de l'ingestion ; ils sont remplaçables via `NerPredictor` et `RelationPredictor`.

## Arborescence annotée

| Chemin | Rôle |
|---|---|
| `README.md` | Installation, commandes de référence, secrets. |
| `docs/GUIDE.md` | Ce guide. |
| `docs/results_baselines.md` | Scores finaux des baselines, copiés des `metrics.json`. |
| `docs/data_contract.md` | Contrat partagé : identifiants, offsets, schémas. |
| `docs/decisions.md` | Décisions d'architecture et justifications. |
| `docs/prediction_format.md` | Formats de prédiction NER et RE. |
| `docs/candidate_policy.md` | Politique des paires candidates. |
| `docs/ingestion.md` | GROBID, TEI, OpenAlex, filtrage. |
| `docs/resolution_report.md` | Résolution d'entités et qualité de l'échantillon. |
| `docs/error_analysis_baselines.md` | Analyse d'erreurs SciERC. |
| `docs/error_analysis_baselines_scier.md` | Analyse d'erreurs SciER. |
| `docs/figures/` | Graphiques PNG et `SOURCES.md`. |
| `notebooks/` | Notebooks d'exploration, de baselines et d'ingestion. |
| `configs/datasets/` | Labels, chemins et listes de types. |
| `configs/graph/` | Mappings SciERC vers le vocabulaire du graphe. |
| `configs/ingestion.yaml` | GROBID, OpenAlex, seuils de filtrage et de résolution, prédicteurs optionnels. |
| `configs/models/baselines.json` | Grilles et hyperparamètres des baselines. |
| `configs/resolution/` | Alias validés (`aliases_v1.json`, encore vide) et propositions. |
| `schemas/` | JSON Schema Draft 2020-12, y compris `graph_*_record.json`. |
| `src/rke/data/` | Adaptateurs, NER, relations, export graphe, audit. |
| `src/rke/baselines/` | Entraînement CRF et régression logistique. |
| `src/rke/evaluation/` | Évaluateur commun NER et RE. |
| `src/rke/inference/predictors.py` | Interfaces `NerPredictor` et `RelationPredictor`. |
| `src/rke/ingestion/` | GROBID, TEI, OpenAlex, filtrage, résolution, paquet. |
| `src/rke/cli.py` | Point d'entrée `python -m rke.cli`. |
| `scripts/run_grobid.ps1` et `scripts/run_grobid.sh` | Démarrage de GROBID. |
| `scripts/evaluate.py` | Enveloppe de `python -m rke.cli evaluate`. |
| `scripts/make_figures.py` | Génération reproductible des figures. |
| `scripts/rke.ps1` | Enveloppe PowerShell de la CLI. |
| `data/raw/*/MANIFEST.json` | Manifestes de téléchargement des corpus. |
| `data/interim/` | Sorties intermédiaires, hors dépôt. |
| `data/processed/` | Jeux versionnés et paquets d'ingestion, hors dépôt. |
| `data/pdfs_local/` | PDF d'essai, hors dépôt. |
| `artifacts/` | Modèles, métriques et audits. Seuls `artifacts/data_audit_*.json` sont suivis. |
| `tests/` | Tests unitaires et d'intégration. |
| `requirements.txt` | Dépendances d'exécution. |
| `requirements-dev.txt` | Matplotlib, Jupyter et nbconvert. |
| `.env.example` | Modèle de la variable `OPENALEX_API_KEY`, sans valeur. |

## Prérequis d'exécution

Cette section est obligatoire avant d'entraîner, d'évaluer ou d'ingérer un PDF.

### 1. Installation

Python 3.11 uniquement. Commandes exactes du README.

Windows :

```powershell
$python311 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
& $python311 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

Linux et Kaggle :

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

Pour les figures et les notebooks :

```bash
python -m pip install -r requirements-dev.txt
```

Entraîner ou évaluer un modèle demande l'environnement Python, les jeux `data/processed/` et, pour les baselines déjà entraînées, les poids sous `artifacts/models/`. GROBID et OpenAlex ne sont pas nécessaires.

Ingérer un PDF demande en plus Docker, GROBID, le modèle spaCy `en_core_web_sm` déjà listé dans `requirements.txt`, les baselines SciERC par défaut, et soit une clé OpenAlex, soit `--no-openalex`.

### 2. GROBID

L'image utilisée est `grobid/grobid:0.9.1-crf`. Le service écoute sur le port `8070`. Le conteneur est lancé avec `--ulimit core=0`. Le nom de l'image est lu dans `configs/ingestion.yaml` (`grobid_image`), pas dans le code.

Windows :

```powershell
powershell -File scripts/run_grobid.ps1
```

Linux :

```bash
bash scripts/run_grobid.sh
```

Vérification : `GET http://localhost:8070/api/isalive` doit répondre `true`. Les scripts attendent cette réponse avant tout traitement.

Écart avec le plan : le plan prévoyait `grobid/grobid:0.9.1-full-cpu`, tag absent de Docker Hub, ou `grobid/grobid:0.9.1-full`. L'espace disque disponible impose l'image CRF seulement. L'extraction des en-têtes et des références est un peu moins précise. Pour passer à l'image complète, remplacer `grobid_image` dans `configs/ingestion.yaml` par `grobid/grobid:0.9.1-full`, puis relancer le script GROBID.

Pour un service GROBID dans Docker Compose, déclarer un service qui utilise la même image, publie `8070:8070`, ajoute `--ulimit core=0` (équivalent Compose : `ulimits.core: 0`) et un contrôle de santé sur `/api/isalive`. L'API d'ingestion doit alors pointer `grobid_url` vers ce service.

### 3. OpenAlex

La clé personnelle gratuite se place dans un fichier `.env` local, copié depuis `.env.example`, variable `OPENALEX_API_KEY`. Ce fichier n'est jamais commité.

Les 3 documents fournis sont déjà en cache sous `data/interim/ingestion/openalex/`. Les recharger ou relire leurs paquets ne demande aucune clé.

Sans clé, l'ingestion s'arrête, sauf avec `--no-openalex` :

```bash
python -m rke.cli ingest-pdf --pdf-dir data/pdfs_local --no-openalex
```

Conséquences de `--no-openalex` : `metadata_source` vaut `grobid`, le statut OpenAlex est `unresolved`, les affiliations et les arêtes `CITES` OpenAlex sont absentes. Les métadonnées et les citations sont moins complètes.

### 4. Que faut-il pour faire quoi

| Action | Ce qu'il faut |
|---|---|
| Charger les paquets existants | Aucun service. Les JSONL et `MANIFEST.json` sous `data/processed/scierc/v1/graph/` et `data/processed/ingestion/v1/` suffisent. |
| Entraîner ou évaluer un modèle | Données seulement : `data/processed/`, schémas, `python -m rke.cli evaluate`. Pas de GROBID, pas d'OpenAlex. |
| Ingérer un nouveau PDF | GROBID en marche, plus une clé OpenAlex dans `.env`, ou `--no-openalex`. |

## Par où commencer

### Membre Deep Learning

Lire la section [Prérequis d'exécution](#prérequis-dexécution), partie Installation. Les données d'entraînement sont `data/processed/scierc/v1/ner/`, `data/processed/scierc/v1/relations/`, `data/processed/scier/v1/ner/` et `data/processed/scier/v1/relations/`. Le format de prédiction est dans `docs/prediction_format.md`. L'évaluation commune est `python -m rke.cli evaluate`, documentée dans le README. Les modèles destinés à l'ingestion doivent implémenter `NerPredictor` et `RelationPredictor` dans `src/rke/inference/predictors.py`. Le branchement dans `ingest-pdf` est décrit dans la section Brancher ses propres modèles. Les scores de référence sont dans `docs/results_baselines.md`.

### Membre graphe

Lire la section [Prérequis d'exécution](#prérequis-dexécution) en entier, y compris GROBID dans Docker Compose. Les paquets d'ingestion sont `data/processed/ingestion/v1/<doc_id>/`. Les schémas sont `schemas/graph_*_record.json`. Les règles du contrat sont dans `docs/data_contract.md` et `docs/decisions.md`. L'ingestion depuis l'API réutilise `python -m rke.cli ingest-pdf` : GROBID doit répondre sur `grobid_url`, et OpenAlex exige la clé ou `--no-openalex`. Les paquets déjà écrits se chargent sans PDF ni API.

## Brancher ses propres modèles

Sans option, `ingest-pdf` charge le CRF et la régression logistique SciERC déjà entraînés. Pour utiliser d'autres modèles, sans modifier le code du dépôt, désigner deux classes par leur chemin d'import `package.module:NomDeClasse`. Les classes doivent hériter de `NerPredictor` et `RelationPredictor`. Les arguments du constructeur se passent avec `--predictor-arg cle=valeur`, répétable. Les mêmes valeurs peuvent être écrites dans `configs/ingestion.yaml` : `ner_predictor`, `relation_predictor`, `predictor_args`.

Squelette minimal :

```python
from rke.ids import build_entity_id, build_relation_id
from rke.inference.predictors import NerPredictor, RelationPredictor

class MonNer(NerPredictor):
    def __init__(self, model_path=None):
        self.model_path = model_path
        self.model_name = "mon_ner"
        self.model_version = "1"

    def predict(self, sentences):
        outputs = []
        for sentence in sentences:
            tokens = list(sentence["tokens"])
            if not tokens:
                continue
            outputs.append({
                "schema_version": "1.0",
                "entity_id": build_entity_id(
                    sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], 0
                ),
                "canonical_id": None,
                "doc_id": sentence["doc_id"],
                "source_doc_id": sentence.get("source_doc_id"),
                "sentence_id": sentence["sentence_id"],
                "text": tokens[0],
                "type": "Method",
                "token_start": 0,
                "token_end": 1,
                "char_start": None,
                "char_end": None,
                "score": 0.91,
                "model_name": self.model_name,
                "model_version": self.model_version,
                "is_gold": False,
            })
        return outputs

class MonRe(RelationPredictor):
    def __init__(self, model_path=None):
        self.model_path = model_path
        self.model_name = "mon_re"
        self.model_version = "1"

    def predict(self, sentence, entities):
        if len(entities) < 2:
            return []
        return [{
            "schema_version": "1.0",
            "relation_id": build_relation_id(
                sentence["corpus"], sentence["split"], sentence["doc_id"], sentence["sentence_id"], 0
            ),
            "head_entity_id": entities[0]["entity_id"],
            "tail_entity_id": entities[1]["entity_id"],
            "label": "USED-FOR",
            "score": 0.88,
            "evidence_sentence": sentence["text"],
            "page": sentence.get("page"),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "is_gold": False,
        }]
```

Commande :

```bash
python -m rke.cli ingest-pdf --pdf data/pdfs_local/article3.pdf --no-openalex --ner-predictor mon_paquet.modeles:MonNer --relation-predictor mon_paquet.modeles:MonRe --predictor-arg model_path=artifacts/models/mon_modele
```

`--output-dir artifacts/essai` écrit le paquet et les fichiers intermédiaires sous ce dossier, sans toucher `data/processed/ingestion/v1/`. Le cache TEI reste lu dans `data/interim/ingestion/`.

Champs obligatoires de chaque `entity_record` prédit : `schema_version`, `entity_id`, `doc_id`, `sentence_id`, `text`, `type`, `token_start`, `token_end`, `char_start`, `char_end`, `is_gold` (`false`), `score`, `model_name`, `model_version`. Schéma : `schemas/entity_record.json`. La liste d'entités d'une phrase doit aussi pouvoir former un `ner_prediction` (`example_id`, `entities` avec `token_start`, `token_end`, `type`, `score`, plus `model_name` et `model_version`).

Champs obligatoires de chaque `relation_record` prédit : `schema_version`, `relation_id`, `head_entity_id`, `tail_entity_id`, `label`, `evidence_sentence`, `page`, `is_gold` (`false`), `score`, `model_name`, `model_version`. Schéma : `schemas/relation_record.json`. Chaque relation doit aussi pouvoir former un `re_pair_prediction` (`pair_id`, `label`, `score`, `model_name`, `model_version`).

`model_name` et `model_version` du prédicteur sont repris dans les entités et relations du paquet. Une classe qui n'hérite pas de l'interface est refusée. Une sortie invalide, par exemple un `score` manquant, arrête l'ingestion avec un message précis. Les fixtures de branchement sont `tests/fixtures/external_predictors.py`.

### Relecteur

Lire ce guide, puis `docs/results_baselines.md`, `docs/decisions.md` et `docs/resolution_report.md`. Les figures de `docs/figures/` citent leurs sources dans `docs/figures/SOURCES.md`. Aucun service n'est requis pour relire les rapports. Pour relancer une évaluation, voir [Prérequis d'exécution](#prérequis-dexécution), partie Installation.

## Journal des étapes

### Préparation SciERC

- Objectif : convertir le corpus DyGIE en enregistrements canoniques, BIO, paires et export graphe.
- Décision clé : aplatir le BIO en gardant le span le plus long, parce qu'une séquence BIO ne peut pas porter deux entités chevauchantes. Les entités retirées restent tracées.
- Résultat : train 350 documents, 1861 phrases, 5598 entités canoniques, 5537 entités BIO, 61 retirées ; relations brutes train 3219, gold unique 3215, export graphe train 2143 relations après filtre `Generic`. Sources : `artifacts/data_audit_scierc.json`, `data/processed/scierc/v1/ner/MANIFEST.json`, `data/processed/scierc/v1/graph/MANIFEST.json`.
- Fichier de référence : `docs/decisions.md`, `docs/data_contract.md`.

### Préparation SciER

- Objectif : convertir les fichiers PLM en enregistrements canoniques, BIO et paires, avec quatre splits distincts.
- Décision clé : garder `test_ood` séparé de `test`, et conserver la casse des labels, parce que les métriques doivent rester fidèles au corpus.
- Résultat : train 80 documents, 5575 phrases, 18041 entités ; plafond NER `1.0` (`18041/18041`) ; gold unique des paires train `8736`. Sources : `artifacts/data_audit_scier.json`, `data/processed/scier/v1/ner/MANIFEST.json`, `data/processed/scier/v1/relations/MANIFEST.json`.
- Fichier de référence : `docs/decisions.md`.

### Évaluation

- Objectif : noter tout modèle avec le même script, sans jointure par position.
- Décision clé : IOB2 strict et `--truth flat` comme métrique principale ; `--truth full` rapporte le plafond dû à l'aplatissement.
- Résultat : commande commune `python -m rke.cli evaluate`. Formats dans `docs/prediction_format.md`.
- Fichier de référence : `docs/prediction_format.md`, `docs/results_baselines.md`.

### Baselines SciERC

- Objectif : fournir un CRF NER et une régression logistique RE comme scores de référence.
- Décision clé : régler les hyperparamètres sur `dev` seulement ; `negative_ratio: null` conserve tous les négatifs.
- Résultat, seconde lecture test : NER CRF flat F1 `0.5080978088281994` (`artifacts/metrics/baselines/crf_test_flat/metrics.json`) ; LR gold strict F1 `0.43641482871891135` (`artifacts/metrics/baselines/lr_gold_test_11/metrics.json`) ; LR pipeline strict F1 `0.12843029637760703` (`artifacts/metrics/baselines/lr_pipeline_test_11/metrics.json`).
- Fichier de référence : `docs/results_baselines.md`, `docs/error_analysis_baselines.md`.

### Baselines SciER

- Objectif : mêmes baselines sur SciER, avec lecture unique de `test` et de `test_ood`.
- Décision clé : geler après `dev` (`python -m rke.cli freeze --corpus scier`) avant toute lecture de test.
- Résultat test : NER CRF F1 `0.6993865030674846` (`artifacts/metrics/baselines_scier/crf_test_flat/metrics.json`) ; LR gold strict F1 `0.5665236051502145` (`artifacts/metrics/baselines_scier/lr_gold_test_11/metrics.json`) ; LR pipeline strict F1 `0.32` (`artifacts/metrics/baselines_scier/lr_pipeline_test_11/metrics.json`). `test_ood` : NER F1 `0.4926656550328782`, gold `0.6017988552739166`, pipeline `0.12797992471769135`.
- Fichier de référence : `docs/results_baselines.md`, `docs/error_analysis_baselines_scier.md`.

### Protocole du test protégé

- Objectif : empêcher le choix de modèle sur `test` ou `test_ood`.
- Décision clé : SciER n'a été lu qu'une fois par fichier, `allow_reread: false`. SciERC `test` a été lu deux fois ; les deux lectures sont conservées et documentées.
- Résultat : quatre lignes dans `artifacts/models/test_reads.log` pour SciER. Les tableaux SciERC de `docs/results_baselines.md` sont ceux de la seconde lecture.
- Fichier de référence : `docs/results_baselines.md`.

### Ingestion PDF

- Objectif : extraire phrases, entités et relations de PDF scientifiques.
- Décision clé : image GROBID CRF à cause de l'espace disque ; sélection `key_sections` avec repli `full_text`.
- Résultat : 3 PDF ingérés. Les comptes par document sont recalculés par `scripts/make_figures.py` à partir des JSONL listés dans chaque `MANIFEST.json`.
- Fichier de référence : `docs/ingestion.md`.

### OpenAlex

- Objectif : rattacher chaque PDF à une œuvre, compléter les métadonnées et créer les arêtes `CITES`.
- Décision clé : ordre DOI, puis arXiv, puis titre avec premier auteur ; jamais le premier résultat d'une recherche.
- Résultat : deux documents ont `status` `done` et `match_method` `arxiv` ; le troisième reste `unresolved`. Sources : `documents.jsonl` de chaque paquet sous `data/processed/ingestion/v1/`.
- Fichier de référence : `docs/ingestion.md`, `docs/decisions.md`.

### Résolution d'entités

- Objectif : fusionner les mentions scientifiques de même type de graphe sans fusion floue.
- Décision clé : `canonical_id` déterministe ; RapidFuzz produit seulement `possible_match` ; `aliases_v1.json` reste vide.
- Résultat : populations A 495, B 120, C 220, D 55554 ; précision B `29/30 = 0.9666666666666667` ; précision repondérée A+B `611/615 = 0.9934959349593496`. Source : `docs/resolution_report.md`.
- Fichier de référence : `docs/resolution_report.md`.

## Figures

Les PNG de `docs/figures/` sont produits par :

```bash
python scripts/make_figures.py
```

Chaque figure cite ses fichiers dans `docs/figures/SOURCES.md`.

1. `01_corpus_size_by_split.png` : taille des corpus par split.
2. `02_train_type_distribution.png` : types d'entités et de relations, train.
3. `03_train_sentence_length.png` : longueur des phrases train.
4. `04_baseline_scores.png` : précision, rappel et F1 des baselines.
5. `05_recall_by_distance.png` : rappel par distance, SciERC test.
6. `06_resolution_strata.png` : résolution d'entités par strate.
7. `07_ingestion_filter_counts.png` : ingestion des 3 PDF avant et après filtrage.

## Glossaire

- **BIO** : encodage d'entités par token (`B-`, `I-`, `O`). Une séquence plate ne porte pas deux entités chevauchantes.
- **strict vs bornes seules** : le score strict exige les bornes et le type ou le label ; le score bornes seules ignore le type ou le label et ne garde que les spans ou les paires.
- **gold vs pipeline** : en mode gold, la RE voit les entités annotées ; en mode pipeline, elle voit les entités prédites.
- **flat vs full** : `--truth flat` compare au BIO plat ; `--truth full` compare aux entités canoniques, y compris les imbrications retirées du BIO.
- **test_ood** : split SciER hors distribution, jamais fusionné avec `test`.
- **canonical_id** : identifiant de fusion `{graph_type}:{sha256(graph_type|nom_normalisé)}`.

## Documents liés

- [Résultats des baselines](results_baselines.md)
- [Contrat de données](data_contract.md)
- [Décisions](decisions.md)
- [Rapport de résolution](resolution_report.md)
- [Ingestion PDF](ingestion.md)
- [Analyse d'erreurs SciERC](error_analysis_baselines.md)
- [Analyse d'erreurs SciER](error_analysis_baselines_scier.md)
- [Formats de prédiction](prediction_format.md)
- [Politique des candidats](candidate_policy.md)
- [Sources des figures](figures/SOURCES.md)
