# Analyse d'erreurs des baselines SciERC

Les chiffres de cette note viennent des `metrics.json` d'évaluation. Les causes sont des hypothèses, pas des certitudes.

## NER CRF, vérité plate, split test

- F1 micro : 0.5080978088281994
- Précision : 0.5390835579514824
- Rappel : 0.4804804804804805

### Scores par type

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Generic | 0.6666666666666666 | 0.6108786610878661 | 0.6375545851528385 | 239 |
| Material | 0.5039370078740157 | 0.4129032258064516 | 0.4539007092198582 | 155 |
| Method | 0.5783132530120482 | 0.5633802816901409 | 0.5707491082045184 | 426 |
| Metric | 0.5306122448979592 | 0.36619718309859156 | 0.43333333333333335 | 71 |
| OtherScientificTerm | 0.48299319727891155 | 0.416015625 | 0.44700944386149005 | 512 |
| Task | 0.47639484978540775 | 0.42366412213740456 | 0.44848484848484854 | 262 |

### Cinq confusions BIO les plus fréquentes

- `I-OtherScientificTerm` prédit `O` : 162
  - `scierc/test/X96-1059/5` token `items` index 3 phrase `Amorph recognizes NE items in two stages : dictionary lookup and rule application .`
  - `scierc/test/X96-1059/8` token `item` index 9 phrase `When a segment is found to be an NE item , this information is added to the segment and it is used to generate the final output .`
  - `scierc/test/ICCV_2001_47_abs/0` token `--` index 33 phrase `We propose to incorporate a priori geometric constraints in a 3 -- D stereo reconstruction scheme to cope with the many cases where image information alone is not sufficient to accurately recover 3 -- D shape .`
- `B-OtherScientificTerm` prédit `O` : 152
  - `scierc/test/X96-1059/5` token `NE` index 2 phrase `Amorph recognizes NE items in two stages : dictionary lookup and rule application .`
  - `scierc/test/X96-1059/6` token `dictionaries` index 7 phrase `First , it uses several kinds of dictionaries to segment and tag Japanese character strings .`
  - `scierc/test/X96-1059/8` token `NE` index 8 phrase `When a segment is found to be an NE item , this information is added to the segment and it is used to generate the final output .`
- `O` prédit `I-OtherScientificTerm` : 114
  - `scierc/test/ICCV_2001_47_abs/4` token `about` index 13 phrase `They improve the reconstruction results and enforce their consistency with a priori knowledge about object shape .`
  - `scierc/test/ICCV_2001_47_abs/5` token `of` index 6 phrase `The strong description and modeling properties of differential features make them useful tools that can be efficiently used as constraints for 3 -- D reconstruction .`
  - `scierc/test/H01-1049/3` token `personnel` index 4 phrase `Using LCS-Marine , tactical personnel can converse with their logistics system to place a supply or information request .`
- `I-Task` prédit `O` : 93
  - `scierc/test/X96-1059/0` token `of` index 1 phrase `Recognition of proper nouns in Japanese text has been studied as a part of the more general problem of morphological analysis in Japanese text processing -LRB- -LSB- 1 -RSB- -LSB- 2 -RSB- -RRB- .`
  - `scierc/test/X96-1059/3` token `,` index 17 phrase `Our morphological analyzer has done all the necessary work for the recognition and classification of proper names , numerical and temporal expressions , i.e. Named Entity -LRB- NE -RRB- items in the Japanese text .`
  - `scierc/test/ICCV_2001_47_abs/5` token `--` index 22 phrase `The strong description and modeling properties of differential features make them useful tools that can be efficiently used as constraints for 3 -- D reconstruction .`
- `I-Method` prédit `O` : 88
  - `scierc/test/X96-1059/4` token `Amorph` index 5 phrase `The analyzer is called `` Amorph '' .`
  - `scierc/test/ICCV_2001_47_abs/0` token `--` index 11 phrase `We propose to incorporate a priori geometric constraints in a 3 -- D stereo reconstruction scheme to cope with the many cases where image information alone is not sufficient to accurately recover 3 -- D shape .`
  - `scierc/test/ICCV_2001_47_abs/1` token `deformation` index 7 phrase `Our approach is based on the iterative deformation of a 3 -- D surface mesh to minimize an objective function .`

### Erreurs de bornes

- Nombre d'erreurs `wrong_bounds` : 388
- `scierc/test/CVPR_2009_10_abs/8` span [7, 12) type `Task` texte `detection and viewpoint classification tasks`
- `scierc/test/P06-1053/2` span [7, 8) type `OtherScientificTerm` texte `priming`
- `scierc/test/ECCV_2016_204_abs/0` span [15, 17) type `OtherScientificTerm` texte `weighted sum`

### Effet de `Generic` et des entités hors BIO plat

- F1 `Generic` : 0.6375545851528385
- F1 vérité complète : 0.5074155885137268
- Plafond de rappel vérité complète : 0.9881305637982196
- Entités retirées du BIO test : 20

Hypothèse : `Generic` reste plus facile parce que ses mentions sont souvent des pronoms ou des têtes nominales courtes. Hypothèse : les entités imbriquées absentes du BIO plat plafonnent le rappel de `--truth full`, indépendamment de la qualité du CRF.

## Relations, entités gold, split test

- F1 strict : 0.43641482871891135
- F1 bornes seules : 0.43641482871891135

### Scores par relation

| Relation | Précision | Rappel | F1 |
|---|---:|---:|---:|
| COMPARE | 0.5116279069767442 | 0.5789473684210527 | 0.5432098765432098 |
| CONJUNCTION | 0.562874251497006 | 0.7642276422764228 | 0.6482758620689655 |
| EVALUATE-FOR | 0.26244343891402716 | 0.6373626373626373 | 0.3717948717948718 |
| FEATURE-OF | 0.25 | 0.3728813559322034 | 0.29931972789115646 |
| HYPONYM-OF | 0.5555555555555556 | 0.373134328358209 | 0.4464285714285715 |
| PART-OF | 0.3888888888888889 | 0.1111111111111111 | 0.1728395061728395 |
| USED-FOR | 0.4121739130434783 | 0.4446529080675422 | 0.4277978339350181 |

- `PART-OF` : rappel 0.1111111111111111 (7 retrouvées, 56 manquées). La matrice de confusion compte 46 paires `PART-OF` prédites `no_relation`.
- `EVALUATE-FOR` : précision 0.26244343891402716, rappel 0.6373626373626373 (58 retrouvées, 163 faux positifs, 33 manquées).
- Somme des TP par relation dans `metrics.json` : 22 + 94 + 58 + 22 + 25 + 7 + 237 = 465, égale au TP strict.

### Cinq confusions de paires les plus fréquentes

- `no_relation` prédit `USED-FOR` : 333
  - `scierc/test/X96-1059/1#p0-1` tête `It` (Generic) queue `Japanese information extraction` (Task) distance 8
  - `scierc/test/X96-1059/2#p0-4` tête `approach` (Generic) queue `morphological analysis problem` (Task) distance 19
  - `scierc/test/X96-1059/2#p2-1` tête `Japanese text` (Material) queue `Multi-lingual Evaluation Task -LRB- MET -RRB-` (Task) distance 1
- `USED-FOR` prédit `no_relation` : 265
  - `scierc/test/X96-1059/1#p1-0` tête `Japanese information extraction` (Task) queue `It` (Generic) distance 8
  - `scierc/test/X96-1059/2#p1-2` tête `Multi-lingual Evaluation Task -LRB- MET -RRB-` (Task) queue `Japanese text` (Material) distance 1
  - `scierc/test/X96-1059/2#p4-3` tête `morphological analysis problem` (Task) queue `task` (Generic) distance 2
- `no_relation` prédit `EVALUATE-FOR` : 153
  - `scierc/test/CVPR_2009_18_abs/1#p1-2` tête `pixel-wise differences in image intensity` (Metric) queue `detectors` (Generic) distance 2
  - `scierc/test/CVPR_2009_18_abs/1#p1-3` tête `pixel-wise differences in image intensity` (Metric) queue `histogram-based representations` (Method) distance 4
  - `scierc/test/CVPR_2009_18_abs/3#p3-1` tête `repeatability` (Metric) queue `matching textured scenes` (Task) distance 9
- `no_relation` prédit `CONJUNCTION` : 96
  - `scierc/test/X96-1059/0#p4-3` tête `Japanese text processing` (Task) queue `morphological analysis` (Task) distance 1
  - `scierc/test/H01-1049/1#p0-1` tête `spoken language understanding system` (Method) queue `intelligent mobile agents` (Method) distance 1
  - `scierc/test/P05-1039/1#p4-5` tête `smoothing` (Method) queue `parsing` (Method) distance 1
- `CONJUNCTION` prédit `no_relation` : 57
  - `scierc/test/ICCV_2001_47_abs/2#p0-1` tête `anisotropic meshing` (Method) queue `non-quadratic approach` (Method) distance 2
  - `scierc/test/ICCV_2001_47_abs/2#p1-0` tête `non-quadratic approach` (Method) queue `anisotropic meshing` (Method) distance 2
  - `scierc/test/P06-1018/2#p4-3` tête `TAG` (OtherScientificTerm) queue `dependency grammars` (Method) distance 1

### Taux de rappel par tranche de distance

`distance` est le nombre de tokens strictement entre les deux spans : `max(0, début_droit − fin_gauche)`. Elle vaut 0 pour des spans adjacents ou recouvrants. Les comptes portent sur les 974 relations gold uniques du split test, jointes aux prédictions déjà écrites `lr_gold_test_11.jsonl`. Une relation est retrouvée si sa clé stricte figure parmi les prédictions. Aucune relation gold n'a la distance 0. Les totaux recoupent `metrics.json` : 465 vrais positifs, 509 faux négatifs, rappel 0.47741273100616016.

| Distance | Relations gold | Retrouvées | Manquées | Taux de rappel |
|---|---:|---:|---:|---:|
| 1 | 234 | 162 | 72 | 0.6923076923076923 |
| 2 | 186 | 81 | 105 | 0.43548387096774194 |
| 3-5 | 227 | 115 | 112 | 0.5066079295154186 |
| 6-10 | 192 | 65 | 127 | 0.3385416666666667 |
| 11+ | 135 | 42 | 93 | 0.3111111111111111 |

L'incertitude à 95 % est d'environ ±7 points par ligne. Intervalles de Wald `p ± 1.959963984540054 × √(p(1−p)/n)` :

| Distance | Demi-largeur (points) | Intervalle à 95 % |
|---|---:|---|
| 1 | 5.913547102431244 | [0.6331722212833798, 0.7514431633320048] |
| 2 | 7.125508027172941 | [0.3642287906960125, 0.5067389512394713] |
| 3-5 | 6.503800884314505 | [0.4415699206722735, 0.5716459383585636] |
| 6-10 | 6.693523412020733 | [0.2716064325464593, 0.405476900786874] |
| 11+ | 7.8093260888388984 | [0.2330178502227221, 0.3892043719995001] |

Le rappel groupé des distances ≥ 6 vaut 107 / 327 = 0.327217125382263, intervalle [0.2763625899504947, 0.3780716608140313].

### Réconciliation des 509 relations non retrouvées

`errors.jsonl` écrit chaque faux négatif deux fois, une fois en `strict` et une fois en `bounds_only`. Les comptes ci-dessous sont ceux de la variante `strict` : 471 `relation_missed` et 38 `orientation_inverted`. Leur somme vaut 509, le FN strict de `metrics.json`. Les mêmes 471 et 38 apparaissent en `bounds_only`.

Les 38 `orientation_inverted` se répartissent ainsi : `USED-FOR` 30, `FEATURE-OF` 4, `EVALUATE-FOR` 3, `PART-OF` 1. `COMPARE`, `CONJUNCTION` et `HYPONYM-OF` n'ont aucune inversion.

Les 471 `relation_missed` ne portent pas le label prédit. En joignant chaque clé d'erreur aux prédictions déjà écrites `lr_gold_test_11.jsonl` :

| Issue de la relation gold non retrouvée | Nombre |
|---|---:|
| Prédite `no_relation` | 411 |
| Mauvais label | 60 |
| Orientation inversée | 38 |
| Total | 509 |

Les 471 `relation_missed` sont donc 411 + 60. Les 38 inversions sont des faux négatifs distincts : l'évaluateur les classe à part dès que la paire inverse porte le même label, même si la paire gold n'a pas été prédite `no_relation`.

- `scierc/test/X96-1059/0#p0-3` `PART-OF` distance 15 entre `Recognition of proper nouns` et `morphological analysis`
- `scierc/test/X96-1059/0#p3-4` `USED-FOR` distance 1 entre `morphological analysis` et `Japanese text processing`
- `scierc/test/X96-1059/1#p1-0` `USED-FOR` distance 8 entre `Japanese information extraction` et `It`

### `Generic` et entités absentes du BIO plat

- Relations gold test dont une extrémité est `Generic` : 302
- Relations gold test dont une extrémité est hors BIO plat : 8
- Pipeline, relations gold avec extrémité hors BIO plat : 8
- Pipeline F1 strict : 0.12843029637760703
- Écart F1 strict gold vs pipeline : 0.3079845323413043

Avec une marge d'environ ±7 points par ligne, l'écart entre la distance 1 et chacune des autres tranches est net : les intervalles à 95 % ne se recouvrent pas, et l'écart distance 1 moins distances ≥ 6 vaut 0.3650905669254293, IC 95 % [0.2870957741040603, 0.4430853597467982]. Les autres écarts ne sont pas tous dans la marge. Le creux de la distance 2 par rapport à 3-5 reste dans la marge : différence −0.0711240585476766, IC 95 % [−0.1675980398007151, 0.0253499227053618]. L'écart 6-10 contre 11+ est aussi dans la marge : 0.0274305555555556, IC 95 % [−0.0754231413294323, 0.1302842524405434]. En revanche, 3-5 reste au-dessus de 6-10 hors marge : 0.1680662628487519, IC 95 % [0.0747374454287932, 0.2613950802687106]. Hypothèse : au-delà de 5 tokens, le TF-IDF des tokens intermédiaires capture moins bien le lien. Cette hypothèse n'est pas établie par les seuls taux, et le creux à distance 2 n'est pas distinguable de 3-5 à 95 %. Hypothèse : une extrémité `Generic` ou hors BIO plat rend la paire plus difficile, surtout en pipeline où le CRF doit d'abord retrouver les deux spans.
