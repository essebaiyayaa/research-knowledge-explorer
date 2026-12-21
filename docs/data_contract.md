# Contrat de données partagé

## Version, validation et identifiants

Tous les enregistrements portent `schema_version: "1.0"`. Les fichiers de `schemas/` sont la source de vérité et sont validés avec JSON Schema Draft 2020-12. Un changement incompatible impose une nouvelle version majeure et une migration explicite.

Un exemple utilise `corpus/split/doc_id/sentence_id`. Les identifiants d'entité et de relation sont respectivement `corpus/split/doc_id/sentence_id#e<k>` et `corpus/split/doc_id/sentence_id#r<k>`. `doc_id` et `sentence_id` ne doivent contenir ni `/` ni `#`. Pour une valeur qui contient un caractère hors de `[A-Za-z0-9._-]`, dont un DOI, un nom de fichier, un espace ou une parenthèse, `rke.ids.safe_record_component` utilise `safe_source_id` : slug normalisé puis préfixe SHA-256 stable. La valeur brute est conservée dans `source_doc_id` des enregistrements de phrase, d'entité et de document.

Une paire orientée utilise `corpus/split/doc_id/sentence_id#p<head_index>-<tail_index>`. Les deux indices sont ceux des identifiants canoniques des entités, donc les deux orientations d'une même paire ont des identifiants distincts.

Les offsets de tokens sont des intervalles `[token_start, token_end)` : `token_start` est inclus et `token_end` est exclu. Si les offsets de caractères sont disponibles, `char_start` et `char_end` correspondent respectivement au début du premier token et à la fin du dernier token du span.

Pour les adaptateurs issus de corpus annotés au niveau document, `source_token_start`, `source_token_end_inclusive` et `sentence_token_offset` conservent les indices d'origine et le décalage de phrase. Les champs canoniques `token_start` et `token_end` restent locaux à la phrase et suivent `[start, end)`.

Pour SciERC à cette étape, `text` est reconstruit exactement par `" ".join(tokens)`. La ponctuation est donc séparée, par exemple `network .`. `token_char_offsets` est calculé sur ce texte reconstruit : chaque paire désigne le début inclus et la fin exclue du token correspondant. Cette reconstruction est une représentation de travail ; elle ne remplace pas le texte brut source.

Pour SciER, les indices PLM sont globaux au document et la borne finale est incluse. L'adaptateur les convertit en indices de tokens locaux à la phrase, avec `token_end` exclusif. `doc_id` est l'identifiant sûr ; `source_doc_id` conserve la valeur d'origine du fichier PLM. Les splits écrits sont `train`, `dev`, `test` et `test_ood`. `test_ood` n'est jamais fusionné avec `test`.

Les exemples NER plats SciERC v1 sont dans `data/processed/scierc/v1/ner/` et suivent `schemas/ner_example.json`. Les champs `entities` contiennent seulement les entités encodées dans BIO ; `dropped_entities` rend traçables les entités retirées par la règle de chevauchement. La valeur sentinelle `-100` n'est jamais écrite dans ces fichiers : le modèle à sous-tokens l'ajoutera côté entraînement.

Les fichiers `dropped_entities_train.jsonl` et `dropped_entities_dev.jsonl` du même dossier sont des fichiers d'audit des entités retirées de l'aplatissement BIO. Aucun schéma n'est publié pour ces fichiers. Chaque ligne décrit une entité retirée et porte les champs suivants : `schema_version`, `example_id`, `corpus`, `split`, `doc_id`, `source_doc_id`, `sentence_id`, `entity_id`, `token_start`, `token_end`, `type`, `containing_entity_id` (l'entité conservée qui contient le span retiré) et `reason` (`overlap_longest_span`).

Les exemples NER plats SciER v1 sont dans `data/processed/scier/v1/ner/`. SciER n'a aucun chevauchement d'entités : le BIO est complet, `dropped_entities` est vide et le plafond de rappel mesuré vaut `1.0` sur `train`, `dev`, `test` et `test_ood`. Les types restent `Dataset`, `Method` et `Task`.

`sentence_record.split` accepte `train`, `dev`, `test`, `test_ood` et `inference`. `inference` est réservé aux phrases extraites d'un PDF et porte `corpus: "ingestion"`.

Pour tout `entity_record` ou `relation_record` avec `is_gold: false`, `score`, `model_name` et `model_version` sont obligatoires et non nuls. Les valeurs gold peuvent laisser ces champs à `null`.

## Noms de relations

L'entraînement et l'évaluation gardent strictement le label fourni par le corpus. À la frontière du paquet graphe, le nom Neo4j est obtenu en remplaçant chaque tiret du label par un underscore.

| Label du corpus | Label paquet graphe |
|---|---|
| `USED-FOR` (SciERC) | `USED_FOR` |
| `Part-Of` (SciER) | `PART_OF` |
| tout autre label avec `-` | même label en majuscules avec `-` remplacé par `_` |

Les labels des corpus restent dans leur casse exacte jusqu'aux métriques. Pour SciER, cela signifie `Part-Of`, `Compare-With`, `Synonym-Of`, et les autres labels tels qu'ils apparaissent dans les fichiers PLM. Le mapping s'applique uniquement à la frontière du graphe et aux relations SciERC retenues pour le graphe. SciER n'est pas chargé dans le graphe : ses relations restent dans les fichiers d'évaluation.

Les tables exhaustives de cet export sont `configs/graph/scierc_type_map.json` et `configs/graph/scierc_relation_map.json`. La seule fonction autorisée pour cette frontière est `rke.data.graph.convert_graph_label` ; elle échoue explicitement lorsqu'un type ou label est absent de sa table. Aucun remplacement implicite de tiret ou de casse ne doit être ajouté ailleurs.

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

## Paires de relations SciERC

`schemas/pair_record.json` décrit les paires exhaustives de `data/processed/scierc/v1/relations/`. Les champs `head_in_bio` et `tail_in_bio` indiquent l'appartenance à la vérité BIO plate ; ils ne filtrent jamais les candidats. `no_relation` est un label de paire seulement, interdit dans `relation_record` et dans l'export graphe. La politique complète est versionnée dans `docs/candidate_policy.md`.

## Paires de relations SciER

Les paires SciER v1 sont dans `data/processed/scier/v1/relations/`, avec `train`, `dev`, `test` et `test_ood` séparés. La politique de candidats est la même que SciERC : intra-phrase, toutes les paires ordonnées, négatifs exhaustifs. `Compare-With` et `Synonym-Of` sont symétriques : une relation gold produit deux lignes de paires. Les labels restent dans la casse du corpus. `evaluate` charge les types et les relations symétriques depuis `configs/datasets/scier_labels.json`.

## Export gold graphe SciERC

Les quatre JSONL de `data/processed/scierc/v1/graph/` ont chacun un schéma minimal distinct : `graph_document_record.json`, `graph_sentence_record.json`, `graph_entity_record.json` et `graph_relation_record.json`. Les documents conservent seulement l'identité, le split, les métadonnées inconnues à `null` et l'état `done`. Les entités gardent à la fois le type source et le type de graphe. Les relations gardent le label source, le label de graphe, leur phrase de preuve, `page: null`, `model_name: "gold-annotation"`, `model_version: "scierc-v1"`, `is_gold: true`, `score: null` et `canonical_id: null` pour les entités. Cela fournit à Neo4j la provenance nécessaire sans inventer une métadonnée, un score ou une résolution.

## Normalisation des noms d'entités

`rke.ingestion.names.normalize_entity_name` produit une clé de comparaison. La forme affichée n'est pas modifiée. Les règles, dans l'ordre, sont :

1. Unicode NFKC ;
2. unification des tirets Unicode vers `-` ;
3. espaces répétés réduits à un espace ;
4. ponctuation ou parenthèse non fermée retirée en bord, par exemple `Scientific Information Extractor ( SCIIE` devient `scientific information extractor` ;
5. casse normalisée ;
6. déterminants de tête retirés : `the`, `this`, `our`, `a`, `an` ;
7. pluriel simple vers singulier (`datasets` vers `dataset`) ;
8. suffixe générique final `model`, `method`, `approach` ou `algorithm` retiré seulement si le reste compte au moins 2 tokens et au moins 4 caractères. `language model` ne devient jamais `language`.

Les alias ne viennent que de `configs/resolution/aliases_v1.json`. `canonical_id` vaut `{graph_type}:{sha256(graph_type|nom_normalisé)}`. Deux types de graphe distincts ne fusionnent jamais.

## Paquet d'ingestion

Chaque document ingéré produit `data/processed/ingestion/v1/<doc_id>/` avec `documents.jsonl`, `sentences.jsonl`, `entities.jsonl`, `relations.jsonl`, `persons.jsonl`, `organizations.jsonl`, `authored.jsonl`, `affiliated_with.jsonl`, `cites.jsonl`, `mentions.jsonl` et `MANIFEST.json`. Les schémas `graph_*_record.json` acceptent des champs optionnels de provenance : `match_method`, `metadata_source`, `quality_flags`, `element_type`, `selection_method`, `head_canonical_id`, `tail_canonical_id`. Ces ajouts sont rétrocompatibles avec l'export gold ; `schema_version` reste `1.0`.

## Conflits d'orientation

Une paire non ordonnée de mentions filtrées est classée dans une seule catégorie :

| Catégorie | Définition | Règle proposée, non appliquée |
|---|---|---|
| (a) | Relation symétrique (`CONJUNCTION`, `COMPARE`) prédite avec le même label dans les deux sens. | Garder une seule arête non orientée, sans doublon. |
| (b) | Relation orientée prédite avec le même label dans les deux sens. | Garder le score le plus élevé ; en cas d'égalité, le plus petit `relation_id`. |
| (c) | Deux labels différents pour la même paire non ordonnée. | Garder le score le plus élevé ; en cas d'égalité, le plus petit `relation_id`. |

Ces règles doivent être évaluées sur SciERC dev avec `evaluate.py` avant toute adoption. Aucune n'est appliquée au paquet actuel.

## Mentions `garbled_text`

Une mention reçoit `garbled_text` si au moins 60 % de ses tokens ont un seul caractère et qu'elle compte au moins 4 tokens, ou si elle n'a aucun mot de 3 lettres ou plus et compte au moins 2 tokens. `ID` reste valide. Les seuils ne sont réglés sur aucun test annoté. Les mentions marquées restent dans `data/interim/ingestion/<doc_id>/entities_garbled.jsonl` et ne sont pas écrites dans le paquet graphe. Les relations dont une extrémité est marquée sont aussi absentes du paquet.

## Échantillon d'annotation de résolution

`data/interim/ingestion/resolution_sample.csv` tire 80 paires avec la graine 11, après exclusion des mentions `garbled_text`. Les strates sont :

| Strate | Définition | Taille visée |
|---|---|---|
| A | Paires fusionnées dont les deux mentions ont exactement la même chaîne. | 10 |
| B | Paires fusionnées dont les écritures diffèrent (casse, pluriel, déterminant, ponctuation). | jusqu'à 30 |
| C | Paires non fusionnées mais proches : `possible_match`, ou similarité RapidFuzz du nom normalisé entre 80 inclus et le seuil 90 exclu. | jusqu'à 25 |
| D | Paires de même type non fusionnées hors C, tirées au hasard, pour estimer les fusions manquées. | le reste jusqu'à 80 |

Si A, B ou C a moins de paires disponibles, le manque est complété par D. Les tailles de population ci-dessous portent sur les 3 PDF d'essai, hors `garbled_text` : A = 495, B = 120, C = 220, D = 55554. L'échantillon tiré contient A = 10, B = 30, C = 25, D = 15. Aucune strate n'était trop petite.
