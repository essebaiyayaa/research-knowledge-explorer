# Ingestion PDF avec GROBID

Cette phase extrait la structure d'un PDF, écrit des `document_record` et des `sentence_record`, puis appelle uniquement `NerPredictor` et `RelationPredictor`. OpenAlex et la résolution d'entités sont hors périmètre.

## Image Docker

Le plan prévoyait `grobid/grobid:0.9.1-full-cpu`, tag absent de Docker Hub, ou `grobid/grobid:0.9.1-full`. L'espace disque disponible impose l'image légère `grobid/grobid:0.9.1-crf`. Le nom de l'image est lu dans `configs/ingestion.yaml` (`grobid_image`), pas dans le code, afin de pouvoir revenir plus tard à l'image complète.

Écart avec le plan : l'extraction utilise seulement les modèles CRF, sans modèles de deep learning. L'extraction des en-têtes et des références est un peu moins précise. GROBID 0.9.1 répond sur `/api/version`.

Commande officielle CRF, revérifiée dans la documentation GROBID :

```bash
docker run --rm --init --ulimit core=0 -p 8070:8070 grobid/grobid:0.9.1-crf
```

Les scripts `scripts/run_grobid.ps1` et `scripts/run_grobid.sh` lisent `grobid_image`, démarrent le conteneur avec `--init` et `--ulimit core=0`, puis attendent `GET /api/isalive` avant tout traitement.

```powershell
powershell -File scripts/run_grobid.ps1
python -m rke.cli ingest-pdf --pdf-dir data/pdfs_local
```

## Client, cache et états

`GrobidClient` applique le timeout, un nombre limité de tentatives avec backoff, et la taille maximale `max_pdf_bytes: 20971520` (20 Mo, spécification UI). Le cache disque a pour clé le SHA-256 du PDF. Le TEI brut est écrit sous `data/interim/ingestion/tei/`. Un échec HTTP ou une réponse qui n'est pas un TEI lève une erreur. Le fichier `data/interim/ingestion/status.jsonl` conserve l'état par papier : `downloaded`, `parsed`, `failed`, `scanned_suspected`.

## Parseur TEI

`TeiParser` extrait le titre, le DOI et l'arXiv ID de l'en-tête, les auteurs et affiliations bruts, l'abstract, les sections, les phrases, les références, et la page lorsque GROBID fournit `coords`. La langue est détectée avec `langdetect` sur l'abstract. Un PDF sans texte est marqué `scanned_suspected`, message `No text found; this looks like a scanned document`. GROBID 0.9.1 peut aussi répondre HTTP 500 `[NO_BLOCKS] PDF parsing resulted in empty content` : cet échec est traité comme le même état. Un abstract non anglais échoue avec `Only English papers are supported`.

Modes de sections : `abstract_only`, `key_sections` (abstract et titres contenant method, experiment ou evaluation) et `full_text`. Chaque section porte une raison d'inclusion ou d'exclusion.

## Sorties

Les phrases ont `corpus: ingestion` et `split: inference`. L'identifiant de phrase est dérivé de l'index de section, du titre et du rang. `doc_id` est le SHA-256 du PDF. Le texte conservé est celui de GROBID. La provenance (hash du PDF, version GROBID, section, page) est dans le `sentence_record` pour la section et la page, et dans `provenance.json` pour le hash et la version. Une seconde exécution réécrit les mêmes identifiants : aucune phrase n'est dupliquée.

Tant que d'autres modèles ne sont pas branchés, l'implémentation par défaut charge le CRF SciERC `artifacts/models/crf/crf.joblib` et la régression logistique `artifacts/models/logistic_regression/lr_seed_11.joblib`. Chaque prédiction porte `model_name` et `model_version`. Le tokenizer spaCy `en_core_web_sm` diffère de celui des corpus d'entraînement ; l'écart est accepté.

Le seuil de relations est `relation_min_score: 0.5`. Si moins de trois entités sont trouvées, le pipeline affiche `Few scientific entities found` et conserve le papier.

## PDF d'essai et licence

Les PDF d'essai restent dans `data/pdfs_local/`, hors dépôt. Les TEI produits restent dans `data/interim/`, hors dépôt. Aucune fixture TEI issue de ces PDF n'est versionnée tant que la licence de l'article n'est pas confirmée. Les tests du parseur lisent un TEI réel local s'il est présent, et sont sautés sinon.

## Limites observées

GROBID n'est pas la vérité absolue. L'OCR est hors périmètre. Un en-tête peut mal lire un nom d'auteur ou un titre. Les affiliations de l'image CRF sont moins précises que celles de l'image complète.
