# Résolution d'entités

## Méthode

La fusion des mentions scientifiques est déterministe et n'utilise pas le score flou pour fusionner.

`rke.ingestion.names.normalize_entity_name` produit une clé de comparaison. La forme affichée n'est pas modifiée. Les règles, dans l'ordre, sont : Unicode NFKC ; unification des tirets Unicode vers `-` ; espaces répétés réduits à un espace ; ponctuation ou parenthèse non fermée retirée en bord ; casse normalisée ; déterminants de tête retirés (`the`, `this`, `our`, `a`, `an`) ; pluriel simple vers singulier ; suffixe générique final `model`, `method`, `approach` ou `algorithm` retiré seulement si le reste compte au moins 2 tokens et au moins 4 caractères.

Les alias ne viennent que de `configs/resolution/aliases_v1.json`, encore vide. `canonical_id` vaut `{graph_type}:{sha256(graph_type|nom_normalisé)}`. Deux types de graphe distincts ne fusionnent jamais. Un score RapidFuzz `fuzz.ratio` sur les noms normalisés, au moins égal à `resolution_similarity_threshold` (`90` dans `configs/ingestion.yaml`), produit seulement `possible_match`. Aucune fusion floue n'est appliquée.

Les mentions `garbled_text` sont exclues du paquet et de l'échantillon. L'échantillon de 80 paires est `data/interim/ingestion/resolution_sample.csv`, graine 11. Populations sur les 3 PDF, hors `garbled_text` : A = 495, B = 120, C = 220, D = 55554. Échantillon : A = 10, B = 30, C = 25, D = 15.

## Annotation

L'annotation porte sur l'échantillon de 80 paires `data/interim/ingestion/resolution_sample.csv`. Ce fichier d'origine reste la référence et n'est pas modifié. SHA-256 vérifié : `d0b81f5f6139cfcb04c0df0b1b6fc1d9900efe5d294a171dc8e4240c606e7107`.

Le fichier d'annotation est `data/interim/ingestion/resolution_annotation.csv`. Il est encodé en UTF-8 avec BOM et séparé par des points-virgules. Les colonnes, dans cet ordre, sont : `pair_id`, `mention_1`, `mention_2`, `type_1`, `type_2`, `contexte_1`, `contexte_2`, `label_propose`, `raison`, `label`. Contrôle : 10 colonnes, 80 lignes, `contexte_1` et `contexte_2` présents et non vides.

L'annotation est à l'aveugle. Le fichier d'annotation ne contient ni `document_1`, ni `document_2`, ni `strate`, ni `system_decision`. `pair_id` est identique à celui de l'échantillon. `contexte_1` et `contexte_2` sont la phrase d'où vient chaque mention, tirée de `sentences.jsonl` du paquet, tronquée à 250 caractères autour de la mention.

Les étiquettes proviennent de deux lectures indépendantes, puis d'une réconciliation. La première lecture a rempli `label_propose` et `raison` uniquement à partir des colonnes du fichier d'annotation, sans voir la décision du système ni la strate. Règle : `same` si les deux mentions désignent le même concept scientifique (casse, pluriel, ponctuation, déterminant ou abréviation du même terme ne comptent pas) ; `different` sinon ; dans le doute, `different` avec la raison `doute`. La seconde lecture a classé `same` les paires pair-001 à pair-040, pair-041, pair-043, pair-051, pair-054, pair-057, pair-060 et pair-061, et `different` les autres, dont pair-059 par la règle du doute. Pour chaque désaccord, la seconde lecture a d'abord été appliquée dans `label` et la première proposition a été conservée dans `label_propose`. `system_decision` et la strate n'ont pas été consultées pour trancher.

`pair-034` a ensuite été corrigé : `contexte_1` désigne la tâche SciIE, `contexte_2` désigne le système SCIIE, donc le label final est `different`. La proposition initiale était correcte. Après cette correction, `label` et `label_propose` coïncident sur les 80 paires.

Le nombre de désaccords est 0.

## Précision des fusions et fusions manquées

Les mesures utilisent `label` après réconciliation. Les intervalles sont des intervalles de Wilson à 95 %, avec `z = 1.96`, sans arrondi.

### Par strate

| Strate | Quantité mesurée | k | n | proportion | Wilson 95 % |
|---|---|---:|---:|---:|---|
| A | précision (`same` parmi les fusions) | 10 | 10 | 1.0 | [0.7224598312333834, 1.0] |
| B | précision (`same` parmi les fusions) | 29 | 30 | 0.9666666666666667 | [0.8332924860304112, 0.9940915620051425] |
| C | fusions manquées (`same` parmi les non-fusions proches) | 7 | 25 | 0.28 | [0.14283673837381572, 0.47576971896558296] |
| D | `same` parmi les non-fusions hors C | 0 | 15 | 0.0 | [0.0, 0.20388926630434784] |

La borne inférieure de D est écrite `0.0` ; la valeur négative brute est un artefact numérique.

### Précision repondérée des strates A et B

Poids de population : A 495, B 120, total 615.

- poids A = 495/615 = 0.8048780487804879
- poids B = 120/615 = 0.1951219512195122
- précision A = 10/10 = 1.0
- précision B = 29/30 = 0.9666666666666667
- précision repondérée = (495 × 1.0 + 120 × 29/30) / 615 = (495 + 116) / 615 = 611/615 = 0.9934959349593496

### Strate C

La proportion de `same` dans l'échantillon C est 7/25 = 0.28, intervalle de Wilson [0.14283673837381572, 0.47576971896558296]. Multipliée par la population 220, cela donne 61.6 paires. Ce produit est une indication descriptive, pas une estimation validée hors échantillon.

### Strate D, règle de trois

Les 15 paires de D ont toutes le label `different`. Aucun `same` n'est observé. La règle de trois donne une borne supérieure 3/15 = 0.2. C'est un simple contrôle, pas une estimation du taux de fusions manquées dans la population D de 55554 paires.

## Erreurs

### Fusions faites avec label `different` (strates A et B)

Aucune paire.

### Fusions manquées avec label `same` (strate C)

- `pair-041` : `relation extraction task` / `relation extraction`
  - `This indicates that performing LLMs for this endto-end relation extraction task by decomposing it into seperate NER and RE processes yields better results than joint extraction.`
  - `For entity recognition and relation extraction, P (E * | D) and P (R * | D) are computed with the definition in Equation (2).`
- `pair-043` : `relation extraction task` / `relation extraction`
  - `This indicates that performing LLMs for this endto-end relation extraction task by decomposing it into seperate NER and RE processes yields better results than joint extraction.`
  - `All three tasks of entity recognition, relation extraction, and coreference resolution are treated as multinomial classification problems with shared span representations.`
- `pair-051` : `information extraction` / `information extraction tasks`
  - `This is because (Wadhwa et al., 2023;Hu et al., 2024) demonstrated that when using LLMs for information extraction, the generated results might have the same meaning as in the input text but differs in surface form.`
  - `Previous works (Wan et al., 2023;Jimenez Gutierrez et al., 2022;Ma et al., 2023) showed that information extraction tasks are very challenging for LLMs compared to supervised methods.`
- `pair-054` : `SCIERCdataset` / `SCIERC dataset`
  - `We compare our model with the following baselines on SCIERCdataset:`
  - `We observe less gain compared to the SCIERC dataset mainly because there are no coference links, and the relation types are not comprehensive.`
- `pair-057` : `relation extraction` / `Relation extrac-`
  - `This indicates that extracting unseen entities is more challenging for supervised models compared to relation extraction, which is further supported by the slight decline in RE performance for PURE and PL-Marker in OOD compared to ID.`
  - `Relation extrac-`
- `pair-060` : `relation extraction task` / `relation extraction`
  - `This indicates that performing LLMs for this endto-end relation extraction task by decomposing it into seperate NER and RE processes yields better results than joint extraction.`
  - `For example, Entity recognition (65.7) benefits from both coreference resolution (67.5) and relation extraction (66.8).`
- `pair-061` : `❷ annotation notes` / `annotation notes`
  - `Specifically, for each task, we include two additional instruction components: ❶ label definitions and ❷ annotation notes.`
  - `For annotation notes, we derive suitable instructions from the human annotation guidelines (see Appendix E) for each task and provide them to the LLMs.`

## Seuil flou sur la strate C

Le seuil actuel (`90`) ne fusionne pas : il marque seulement `possible_match`. Les comptes ci-dessous décrivent ce que donnerait une fusion hypothétique des paires de l'échantillon C dont le score RapidFuzz des noms normalisés est au moins égal au seuil. Aucun nouveau seuil n'est adopté.

Scores des 7 `same` de C : pair-041 88.37209302325581 ; pair-043 88.37209302325581 ; pair-051 89.79591836734694 ; pair-054 96.2962962962963 ; pair-057 85.71428571428572 ; pair-060 88.37209302325581 ; pair-061 93.75.

| Seuil | `same` capturés | `different` fusionnés à tort |
|---|---:|---:|
| 85 | 7 (`pair-041`, `pair-043`, `pair-051`, `pair-054`, `pair-057`, `pair-060`, `pair-061`) | 1 (`pair-065`) |
| 90 | 2 (`pair-054`, `pair-061`) | 0 |
| 95 | 1 (`pair-054`) | 0 |

À 90, les deux `same` capturés sont déjà des `possible_match` non fusionnés. À 85, `pair-065` (`annotating scientific texts` / `annotating scientific entities ( Task`, score 88.88888888888889, label `different`) serait fusionnée à tort.

## Alias proposés

Les fusions manquées de la strate C suggèrent les entrées de `configs/resolution/aliases_proposed.json`. `configs/resolution/aliases_v1.json` n'a pas été modifié.

## Orientation

Évaluation sur SciERC dev uniquement, baseline LR graine 11, mode entités gold, `scripts/evaluate.py`. Les règles sont implémentées derrière `resolve_orientation_conflicts: false`. Elles n'ont pas été activées dans la configuration ni dans les paquets.

Conflits observés dans les prédictions gold dev : 150 paires, dont 111 de catégorie (a), 26 de catégorie (b) et 13 de catégorie (c). Pour le mode gold, l'égalité de score est départagée par le plus petit `pair_id`, faute de `relation_id` dans les prédictions de paires.

| Variante | F1 strict | F1 bornes seules | TP / FP / FN strict | Fichier |
|---|---|---|---|---|
| avant toute règle | 0.4435564435564435 | 0.4435564435564435 | 222 / 324 / 233 | `artifacts/metrics/orientation_dev/before/metrics.json` |
| après (a) | 0.4435564435564435 | 0.4435564435564435 | 222 / 324 / 233 | `artifacts/metrics/orientation_dev/a/metrics.json` |
| après (b) | 0.43897435897435894 | 0.43897435897435894 | 214 / 306 / 241 | `artifacts/metrics/orientation_dev/b/metrics.json` |
| après (c) | 0.4453441295546559 | 0.4453441295546559 | 220 / 313 / 235 | `artifacts/metrics/orientation_dev/c/metrics.json` |
| après (a), (b) et (c) | 0.4407484407484408 | 0.4407484407484408 | 212 / 295 / 243 | `artifacts/metrics/orientation_dev/abc/metrics.json` |

La règle (a) ne change pas le F1 gold, parce que l'évaluateur traite déjà `COMPARE` et `CONJUNCTION` comme non orientées. La règle (b) baisse le F1. La règle (c) le monte légèrement. L'application conjointe baisse le F1.

## Paquets

Les paquets des 3 PDF ont été régénérés avec la configuration actuelle, `resolve_orientation_conflicts` restant faux. Chaque ligne a été validée contre les schémas `graph_*_record.json`. Les `MANIFEST.json` ont été mis à jour. Les paquets se chargent sans relire le PDF ni appeler d'API.

## Limites

- L'échantillon compte 80 paires seulement.
- Trois documents seulement ont été ingérés.
- La strate D ne fournit qu'un contrôle par la règle de trois, pas une estimation.
- Les 80 labels ont été réconciliés, puis `pair-034` a été corrigé. Après cette correction, le nombre de désaccords est 0.
- Les baselines ne sont pas optimisées pour l'ingestion PDF.
- En pipeline, les relations prédites sont souvent fausses ; l'évaluation d'orientation ci-dessus porte sur les entités gold de SciERC dev, pas sur le pipeline PDF.
- Le filtre `garbled_text` a été relu à la main sur les 50 mentions retirées (1 + 47 + 2). Les 47 mentions de l'article 2 sont illisibles : 5 formules ou symboles, et 42 fragments d'un bloc encodé extrait d'une figure du PDF. La mention de l'article 1 est aussi illisible.
- Faux positifs connus : 2 mentions `N E C` de l'article 3, lettres séparées par l'extraction. Aucune relation ne les touche, donc le graphe n'en est pas affecté.
- Une exception générale « lettres majuscules isolées » a été étudiée et rejetée, car elle réintroduirait 13 fragments illisibles de l'article 2 (`J A T`, `O R S`, `L T U`, `E T A D U`).

## Décisions restantes

- Relire plus largement les 80 labels si une relecture humaine est exigée. `pair-034` a déjà été corrigé : le label final est `different`.
- Décider si les alias proposés entrent dans `aliases_v1.json`.
- Décider si le seuil flou reste à 90, et s'il doit un jour fusionner au lieu de seulement marquer `possible_match`.
- Décider si une règle d'orientation est adoptée, sachant que (b) et l'application conjointe baissent le F1 gold dev, et que (c) le monte légèrement.
- Décider si une mesure de fusion sur un échantillon plus large, ou une relecture humaine, est nécessaire avant d'utiliser ces chiffres hors de ce contrôle.
