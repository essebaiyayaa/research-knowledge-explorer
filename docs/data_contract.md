# Contrat de données partagé

## Version, validation et identifiants

Tous les enregistrements portent `schema_version: "1.0"`. Les fichiers de `schemas/` sont la source de vérité et sont validés avec JSON Schema Draft 2020-12. Un changement incompatible impose une nouvelle version majeure et une migration explicite.

Un exemple utilise `corpus/split/doc_id/sentence_id`. Les identifiants d'entité et de relation sont respectivement `corpus/split/doc_id/sentence_id#e<k>` et `corpus/split/doc_id/sentence_id#r<k>`. `doc_id` et `sentence_id` ne doivent contenir ni `/` ni `#`. Pour une valeur qui contient un caractère hors de `[A-Za-z0-9._-]`, dont un DOI, un nom de fichier, un espace ou une parenthèse, `rke.ids.safe_record_component` utilise `safe_source_id` : slug normalisé puis préfixe SHA-256 stable. La valeur brute est conservée dans `source_doc_id` des enregistrements de phrase, d'entité et de document.

Les offsets de tokens sont des intervalles `[token_start, token_end)` : `token_start` est inclus et `token_end` est exclu. Si les offsets de caractères sont disponibles, `char_start` et `char_end` correspondent respectivement au début du premier token et à la fin du dernier token du span.

Pour les adaptateurs issus de corpus annotés au niveau document, `source_token_start`, `source_token_end_inclusive` et `sentence_token_offset` conservent les indices d'origine et le décalage de phrase. Les champs canoniques `token_start` et `token_end` restent locaux à la phrase et suivent `[start, end)`.

Pour SciERC à cette étape, `text` est reconstruit exactement par `" ".join(tokens)`. La ponctuation est donc séparée, par exemple `network .`. `token_char_offsets` est calculé sur ce texte reconstruit : chaque paire désigne le début inclus et la fin exclue du token correspondant. Cette reconstruction est une représentation de travail ; elle ne remplace pas le texte brut source.

Les exemples NER plats SciERC v1 sont dans `data/processed/scierc/v1/ner/` et suivent `schemas/ner_example.json`. Les champs `entities` contiennent seulement les entités encodées dans BIO ; `dropped_entities` rend traçables les entités retirées par la règle de chevauchement. La valeur sentinelle `-100` n'est jamais écrite dans ces fichiers : le modèle à sous-tokens l'ajoutera côté entraînement.

`sentence_record.split` accepte `train`, `dev`, `test`, `test_ood` et `inference`. `inference` est réservé aux phrases extraites d'un PDF et porte `corpus: "ingestion"`.

Pour tout `entity_record` ou `relation_record` avec `is_gold: false`, `score`, `model_name` et `model_version` sont obligatoires et non nuls. Les valeurs gold peuvent laisser ces champs à `null`.

## Noms de relations

L'entraînement et l'évaluation gardent strictement le label fourni par le corpus. À la frontière du paquet graphe, le nom Neo4j est obtenu en remplaçant chaque tiret du label par un underscore.

| Label du corpus | Label paquet graphe |
|---|---|
| `USED-FOR` (SciERC) | `USED_FOR` |
| `Part-Of` (SciER) | `PART_OF` |
| tout autre label avec `-` | même label en majuscules avec `-` remplacé par `_` |

Les labels des corpus restent dans leur casse exacte jusqu'aux métriques. Le mapping s'applique uniquement à la frontière du graphe et aux relations SciERC retenues pour le graphe. Les relations propres à SciER ne sont pas chargées dans Neo4j dans la décision par défaut actuelle.

## Types pour le graphe

| Corpus | Type du corpus | Type affiché dans le graphe | Règle |
|---|---|---|---|
| SciERC | `Method` | `Method` | conservé |
| SciERC | `Task` | `Task` | conservé |
| SciERC | `Material` | `Dataset` | correspondance explicite de la spec UI |
| SciERC | `Metric` | `Metric` | conservé |
| SciERC | `OtherScientificTerm` | `Other term` | conservé |
| SciERC | `Generic` | aucun | filtré avant le graphe, conservé pour les métriques |
| SciER | `Dataset`, `Method`, `Task` | aucun par défaut | SciER n'alimente pas le graphe dans la version actuelle |

## Score de confiance CRF

Pour une entité prédite par la CRF, le score est la moyenne des marginales du label BIO prédit sur les tokens de son span. Ce score est obligatoire dans chaque `entity_record` prédit et reste nul pour une vérité terrain.
