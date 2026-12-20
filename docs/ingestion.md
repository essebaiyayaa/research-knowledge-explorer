# Ingestion PDF avec GROBID

Cette phase extrait la structure d'un PDF, écrit des `document_record` et des `sentence_record`, appelle `NerPredictor` et `RelationPredictor`, puis enrichit les métadonnées avec OpenAlex et résout les mentions scientifiques.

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

`GrobidClient` applique le timeout, un nombre limité de tentatives avec backoff, et la taille maximale `max_pdf_bytes: 20971520` (20 Mo, spécification UI). Le cache disque a pour clé le SHA-256 du PDF. Le TEI brut est écrit sous `data/interim/ingestion/tei/`. Un échec HTTP ou une réponse qui n'est pas un TEI lève une erreur. Le fichier `data/interim/ingestion/status.jsonl` conserve l'état courant par papier : `downloaded`, `parsed`, `failed`, `scanned_suspected`. `status_history.jsonl` conserve chaque transition.

## Parseur TEI

`TeiParser` extrait le titre, le DOI et l'arXiv ID de l'en-tête de l'article, jamais depuis les références. Un DOI n'est jamais déduit d'un identifiant arXiv. L'arXiv ID est normalisé en identifiant nu, avec `arxiv_version`, `arxiv_category` et `arxiv_id_raw` dans `metadata.json`. Les anciens identifiants du type `cs.CL/0101001` sont reconnus. Les métadonnées d'affichage (titre, auteurs, titres de références) sont normalisées en NFKC ; la valeur brute reste à côté. Le texte des phrases et leurs offsets ne sont pas normalisés.

La langue est détectée avec `langdetect` sur l'abstract. Un PDF sans texte est marqué `scanned_suspected`, message `No text found; this looks like a scanned document`. GROBID 0.9.1 peut aussi répondre HTTP 500 `[NO_BLOCKS] PDF parsing resulted in empty content` : cet échec est traité comme le même état. Un abstract non anglais échoue avec `Only English papers are supported`.

## Sélection de sections

Modes : `abstract_only`, `key_sections` et `full_text`. Chaque section porte une raison d'inclusion ou d'exclusion.

`key_sections` retient l'abstract et les titres contenant l'un des mots-clés de `configs/ingestion.yaml` : `method`, `model`, `approach`, `experiment`, `evaluation`, `result`, `dataset`, `data`, `implementation`, `analysis`, `discussion`, `baseline`, `ablation`, `architecture`, `setup`, `construction`. Ces titres portent en général la contribution, le protocole et les résultats utiles à l'extraction d'entités et de relations. Sont exclus, même s'ils contiennent un mot-clé : related work, references, bibliography, acknowledgments et appendix, y compris les titres d'annexe du type `C More analysis`. Un titre terminé par `:` ou commençant par `###` n'est pas une vraie section : il hérite de l'inclusion de la section précédente. Dès qu'un titre d'annexe apparaît, toutes les sections suivantes sont exclues, car GROBID aplatit les annexes. Les `div` sans titre, nommés `section-N`, restent soumis à la même règle de mots-clés : un titre artificiel `section-21` ne contient aucun mot-clé, donc la section est exclue. Ce n'est pas la raison d'exclusion des annexes.

Repli configurable : si le mode est `key_sections` et que l'abstract est vide, ou que moins de `min_selected_sentences` phrases sont retenues (`20` par défaut), la sélection bascule sur `full_text` sans les références. La raison `selection_fallback` est écrite dans l'état du papier et dans `sentence_provenance.jsonl`. Les identifiants de phrases restent dérivés de l'index de section, du titre et du rang : une phrase déjà produite garde le même identifiant.

## Indicateurs de qualité

Aucun indicateur ne bloque le traitement. Ils sont écrits dans `quality_flags` de `metadata.json` et de l'état du papier.

| Indicateur | Règle |
|---|---|
| `abstract_empty` | L'abstract GROBID est absent ou vide après suppression des espaces. |
| `few_references` | Le nombre de `biblStruct` est strictement inférieur à `few_references_max` (`10`). |
| `ocr_noise_suspected` | Un titre de section ou une phrase contient `~`, `°` ou le caractère de remplacement Unicode. |
| `figure_titles_as_sections` | Un titre de section hors abstract contient `[`, `]`, `~` ou `---`, commence ou finit par un caractère non alphanumérique, ou compte plus de 12 mots. |
| `garbled_text` | Mention dont au moins 60 % des tokens ont un seul caractère avec au moins 4 tokens, ou qui n'a aucun mot de 3 lettres ou plus et au moins 2 tokens. `ID` n'est pas marqué. Ces mentions restent dans le fichier d'audit et sortent du paquet graphe. |

## Sorties

Les phrases ont `corpus: ingestion` et `split: inference`. `doc_id` est le SHA-256 du PDF. Le texte conservé est celui de GROBID. La provenance (hash du PDF, version GROBID, section, page, repli de sélection, `element_type`) est dans le `sentence_record` pour la section et la page, et dans `provenance.json` plus `sentence_provenance.jsonl` pour le reste. `element_type` vaut `abstract`, `body`, `caption` ou `table` d'après le TEI. Le contenu des tableaux est exclu des phrases envoyées au NER et à la RE ; la légende reste comme `caption`. Les légendes de figures et de tableaux situées après des sections exclues, y compris lorsque GROBID les place en fin de `body`, ne sont pas envoyées au NER. Une seconde exécution réécrit les mêmes identifiants : aucune phrase n'est dupliquée.

Tant que d'autres modèles ne sont pas branchés, l'implémentation par défaut charge le CRF SciERC `artifacts/models/crf/crf.joblib` et la régression logistique `artifacts/models/logistic_regression/lr_seed_11.joblib`. Chaque prédiction porte `model_name` et `model_version`. Le tokenizer spaCy `en_core_web_sm` diffère de celui des corpus d'entraînement ; l'écart est accepté.

Le seuil de relations est `relation_min_score: 0.5`. Les relations sous ce seuil sont écrites à part dans `relations_below_threshold.jsonl`. Les fichiers filtrés pour le graphe retirent les `Generic`, les relations dont une extrémité est `Generic`, et les relations de score inférieur au seuil. Si moins de trois entités sont trouvées, le pipeline affiche `Few scientific entities found` et conserve le papier.

## OpenAlex

La clé est lue dans `.env` par `python-dotenv`, variable `OPENALEX_API_KEY`, et envoyée dans l'en-tête `Authorization: Bearer`. Elle n'entre jamais dans une clé de cache, une URL de trace ou un journal. Sans clé, l'ingestion s'arrête, sauf `--no-openalex`.

Requêtes retenues, d'après la documentation OpenAlex :

- DOI : `GET /works/doi:{doi}`
- arXiv : `GET /works/arxiv:{id}`
- titre : `GET /works?filter=title.search:{titre},publication_year:{année},raw_author_name.search:"{premier auteur}"` avec `per_page` et `select`

Le cache est sous `data/interim/ingestion/openalex/`. La clé de cache est le SHA-256 de la requête normalisée, sans la clé API.

## PDF d'essai et licence

Les PDF d'essai restent dans `data/pdfs_local/`, hors dépôt. Les TEI produits restent dans `data/interim/`, hors dépôt. Aucune fixture TEI issue de ces PDF n'est versionnée : la copie arXiv peut avoir une licence différente de la version ACL, et l'article de 1996 est sous licence non commerciale.

## Limites observées

GROBID n'est pas la vérité absolue. L'OCR est hors périmètre. Un en-tête peut mal lire un nom d'auteur ou un titre. Les affiliations de l'image CRF sont moins précises que celles de l'image complète.
