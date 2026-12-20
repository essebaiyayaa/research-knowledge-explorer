# Analyse d'erreurs des baselines SciER

Les intervalles de Wald de cette note supposent l'indépendance des instances. Les phrases, entités et relations d'un même document sont corrélées. Les intervalles sont donc optimistes, surtout sur `test_ood`, qui ne compte que 6 documents.

Les chiffres viennent des `metrics.json` d'évaluation et des prédictions déjà écrites. Les causes sont des hypothèses, pas des certitudes. Aucune conclusion n'est tirée d'un écart dont l'intervalle à 95 % contient 0.

Les exemples de confusion et d'erreurs sont les trois premiers cas rencontrés dans l'ordre du fichier, pas un tirage aléatoire.

Les graines `11`, `22` et `33` produisent les mêmes labels et les mêmes F1, parce que le réglage retenu a `negative_ratio: null`. Les scores de confiance des fichiers de prédiction peuvent différer ; les labels non. Les tableaux de relations ci-dessous utilisent la graine 11.

`test_ood` est très petit : 83 entités `Dataset`, 9 relations `SubTask-Of`, 2 relations `Trained-With`. Les F1 par classe y sont sans valeur statistique.

`--truth flat` et `--truth full` donnent les mêmes scores NER : le plafond de rappel mesuré vaut `1.0` sur `test` et sur `test_ood`.

## NER CRF, vérité plate, split test

- F1 micro : 0.6993865030674846
- Précision : 0.7471087124132614
- Rappel : 0.6573948439620081
- TP / FP / FN : 1938 / 656 / 1010
- Support gold TP+FN : 2948

### Scores par type

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Dataset | 0.7727272727272727 | 0.4594594594594595 | 0.576271186440678 | 370 |
| Method | 0.7508269018743109 | 0.7206349206349206 | 0.7354211663066954 | 1890 |
| Task | 0.725 | 0.5901162790697675 | 0.6506410256410257 | 688 |

### Cinq confusions BIO les plus fréquentes

- `I-Method` prédit `O` : 466
  - `scier/test/192546007/4` token `-` index 27 phrase `BERT achieves state - of - the - art performance on several NLP tasks including classification and sequence - to - sequence problems , often outperforming task - specific feature engineering or model architecture ; therefore , BERT is poised to be a key component in almost every neural model for NLP tasks .`
  - `scier/test/192546007/5` token `structure` index 13 phrase `Despite the superior performance , it remains unclear whether the self - attentive structure deployed by Transformer or BERT is robust to adversarial attacks compared with other neural networks .`
  - `scier/test/192546007/10` token `-` index 33 phrase `For machine translation , we employ a common seq 2 seq model ( Sutskever et al. , 2 0 1 4 ) , in which both the encoder and decoder are a 2 - layer stacked Bi - LSTM with 5 1 2 hidden units .`
- `O` prédit `I-Method` : 298
  - `scier/test/192546007/0` token `attacks` index 36 phrase `Specifically , we investigate the attention and feature extraction mechanisms of state - of - the - art recurrent neural networks and self - attentive architectures for sentiment analysis , entailment and machine translation under adversarial attacks .`
  - `scier/test/192546007/49` token `attack` index 18 phrase `In addition , we present some successful adversarial examples in Table 9 , and see that the greedy attack can indeed generate natural examples for both models .   2 7 . 5 % 1 0 . 5 % Table 8 : BLEU scores using typo - based attack on LSTM and Transformer translation models .`
  - `scier/test/192546007/50` token `-` index 17 phrase `This is somewhat counter - intuitive - at the first glance one may assume that the self - attention layer is not robust   Original input And in this vein , he passed the prize money of 2 5, 0 0 0 euros on straight away Adv input And as this vein , he passed the prize money of 2 5, 0 0 0 euros on straight away Original output Und in diesem Sinne hat er sofort das Preis geld von 2 5. 0 0 0 Euro über wiesen Adv output Und als diese Art , ging er sofort das Preis geld von 2 5. 0 0 0 Euro weiter Table 9 : Adversarial examples for LSTM and Transformer ( shortened as TF ) models with the target keyword " Art . " in the output . since perturbation in one word can affect all the attention scores .`
- `B-Method` prédit `O` : 279
  - `scier/test/192546007/0` token `attention` index 5 phrase `Specifically , we investigate the attention and feature extraction mechanisms of state - of - the - art recurrent neural networks and self - attentive architectures for sentiment analysis , entailment and machine translation under adversarial attacks .`
  - `scier/test/192546007/4` token `task` index 26 phrase `BERT achieves state - of - the - art performance on several NLP tasks including classification and sequence - to - sequence problems , often outperforming task - specific feature engineering or model architecture ; therefore , BERT is poised to be a key component in almost every neural model for NLP tasks .`
  - `scier/test/192546007/6` token `mainstream` index 5 phrase `We conduct experiments on two mainstream self - attentive models : ( a ) Transformer for neural machine translation , and ( b ) BERT for sentiment and entailment classification .`
- `B-Task` prédit `O` : 174
  - `scier/test/192546007/19` token `classification` index 6 phrase `We evaluate the robustness of the classification models ( for sentiment analysis and entailment ) by the following three criteria : ( a ) the success rate of the attacks misleading the model , ( b ) readability , and ( c ) human accuracy .`
  - `scier/test/192546007/41` token `entailment` index 9 phrase `Our findings are summarized as follows : • The entailment task is more difficult than single - sentence classification , as evidenced by the higher success rates of attacks among all models and attacks . • The greedy - based attacks consistently achieve higher success rates .   Samples illustrated in Table 6 show that the GS - EC method can find more coherent words for the attack , as opposed to GS - GR .`
  - `scier/test/192546007/45` token `translation` index 19 phrase `First , we notice that the success rate of the attacks are below 3 0 % , presumably because translation is substantially more complex compared with the aforementioned text classification tasks .`
- `I-Dataset` prédit `O` : 156
  - `scier/test/192546007/20` token `Task` index 38 phrase `For the experiments on machine translation task , we evaluate the attack success rate and BLEU scores ( Papineni et al. , 2 0 0 2 ) for 2 0 0 sentence pairs in the WMT 1 7 Task ( Bojar et al. , 2 0 1 7 ) .`
  - `scier/test/192546007/43` token `crawl` index 31 phrase `Specifically , for the LSTM model , we train it with 4 5 3 thousand pairs from the Europarl corpus of German - English WMT 1 5 Task 3 , common crawl , and news - commentary .`
  - `scier/test/52169846/7` token `of` index 13 phrase `Some examples of large hierarchical text repositories are web directories ( e.g. Best of the Web 1 , DMOZ 2 , Wikipedia topic classifications 3 ) , library and patent classification schemes ( e.g. Library of Congress Classification 4 , United States Patent Classification 5 ) , or the classification schemes used in medical applications ( e.g. Medical Subject Headings ( MeSH ) 6 ) .`

Hypothèse : les mentions `Method` longues ou coupées par un tiret (`state - of - the - art`, `Bi - LSTM`) perdent souvent les tokens intérieurs. Hypothèse : `Dataset` a le rappel le plus bas parce que ses mentions sont souvent des noms propres multi-tokens, parfois annotés avec le mot `Task` ou `corpus` dans le span.

### Erreurs de bornes

- Nombre d'erreurs `wrong_bounds` : 630
- `scier/test/210702798/157` span [40, 41) type `Task` texte `robotic`
- `scier/test/3627225/0` span [23, 27) type `Method` texte `vanilla meta - learning`
- `scier/test/160009536/21` span [36, 44) type `Method` texte `ResNext ( 4x 3 2 d block )`

Autres comptes d'erreurs NER test : `false_positive` 483, `wrong_type` 346, `missed` 207.

Hypothèse : une partie des `wrong_bounds` vient de spans gold qui incluent une parenthèse, un déterminant ou un adjectif que le CRF coupe.

## NER CRF, vérité plate, split test_ood

- F1 micro : 0.4926656550328782
- Précision : 0.7140762463343109
- Rappel : 0.37606177606177604
- TP / FP / FN : 487 / 195 / 808
- Support gold TP+FN : 1295
- Erreurs `wrong_bounds` : 337

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Dataset | 0.36585365853658536 | 0.3614457831325301 | 0.36363636363636365 | 83 |
| Method | 0.7932960893854749 | 0.41846758349705304 | 0.5479099678456593 | 1018 |
| Task | 0.49206349206349204 | 0.15979381443298968 | 0.2412451361867704 | 194 |

Les F1 par type de `test_ood` sont sans valeur statistique, surtout `Dataset` (support 83).

Cinq confusions BIO les plus fréquentes sur `test_ood` : `B-Method` prédit `O` 508 ; `I-Method` prédit `O` 470 ; `B-Task` prédit `O` 153 ; `I-Task` prédit `O` 151 ; `O` prédit `B-Method` 56.

## Relations, entités gold, split test

- F1 strict : 0.5665236051502145
- F1 bornes seules : 0.5665236051502145
- Relations gold uniques : 1625
- TP / FP / FN strict : 990 / 880 / 635

Sur entités gold, strict et bornes seules coïncident : les bornes des paires gold sont exactes.

### Scores par relation

| Relation | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Benchmark-For | 0.5942028985507246 | 0.9647058823529412 | 0.7354260089686098 | 85 |
| Compare-With | 0.40217391304347827 | 0.32456140350877194 | 0.3592233009708738 | 114 |
| Evaluated-With | 0.5548387096774193 | 0.6564885496183206 | 0.6013986013986015 | 131 |
| Part-Of | 0.36507936507936506 | 0.3026315789473684 | 0.33093525179856115 | 304 |
| SubClass-Of | 0.6172839506172839 | 0.2840909090909091 | 0.3891050583657588 | 176 |
| SubTask-Of | 0.421875 | 0.4153846153846154 | 0.4186046511627907 | 65 |
| Synonym-Of | 0.5054151624548736 | 0.8235294117647058 | 0.6263982102908278 | 170 |
| Trained-With | 0.5365853658536586 | 0.6285714285714286 | 0.5789473684210527 | 35 |
| Used-For | 0.5896103896103896 | 0.8330275229357799 | 0.6904942965779468 | 545 |

Somme des TP par relation : 82 + 37 + 86 + 92 + 50 + 27 + 140 + 22 + 454 = 990, égale au TP strict.

La matrice `pair_confusion` compte des paires orientées. Les scores `per_label` comptent des relations uniques. Pour `Synonym-Of` et `Compare-With`, une relation gold produit deux paires.

### Cinq confusions de paires les plus fréquentes

- `no_relation` prédit `Used-For` : 315
  - `scier/test/192546007/0#p0-4` tête `attention` (Method) queue `sentiment analysis` (Task) distance 21
  - `scier/test/192546007/0#p1-4` tête `feature extraction mechanisms` (Method) queue `sentiment analysis` (Task) distance 17
  - `scier/test/192546007/0#p1-5` tête `feature extraction mechanisms` (Method) queue `entailment` (Task) distance 20
- `no_relation` prédit `Synonym-Of` : 235
  - `scier/test/192546007/7#p1-0` tête `Transformer` (Method) queue `RNN` (Method) distance 1
  - `scier/test/192546007/21#p0-1` tête `LSTM` (Method) queue `BERT` (Method) distance 1
  - `scier/test/192546007/21#p1-0` tête `BERT` (Method) queue `LSTM` (Method) distance 1
- `Part-Of` prédit `no_relation` : 195
  - `scier/test/192546007/0#p0-2` tête `attention` (Method) queue `recurrent neural networks` (Method) distance 12
  - `scier/test/192546007/0#p0-3` tête `attention` (Method) queue `self - attentive architectures` (Method) distance 16
  - `scier/test/192546007/0#p1-2` tête `feature extraction mechanisms` (Method) queue `recurrent neural networks` (Method) distance 8
- `Compare-With` prédit `no_relation` : 147
  - `scier/test/192546007/2#p0-4` tête `Transformer` (Method) queue `recurrent neural networks` (Method) distance 58
  - `scier/test/192546007/2#p1-4` tête `Bidirectional Encoder Representations from Transformers` (Method) queue `recurrent neural networks` (Method) distance 41
  - `scier/test/192546007/2#p4-0` tête `recurrent neural networks` (Method) queue `Transformer` (Method) distance 58
- `no_relation` prédit `Part-Of` : 147
  - `scier/test/192546007/11#p1-0` tête `BERT` (Method) queue `Self - attentive models` (Method) distance 4
  - `scier/test/192546007/11#p2-0` tête `Transformers` (Method) queue `Self - attentive models` (Method) distance 6
  - `scier/test/192546007/12#p2-1` tête `BERT` (Method) queue `BERT` (Method) distance 22

Hypothèse : le classifieur sur-prédit `Used-For` dès qu'une `Method` et une `Task` cooccurrent dans la phrase, même sans lien annoté. Hypothèse : deux noms de modèles proches sont souvent prédits `Synonym-Of` alors que le gold les laisse `no_relation` ou les annote `Compare-With`.

### Réconciliation des 635 relations non retrouvées

`errors.jsonl` écrit chaque faux négatif deux fois, une fois en `strict` et une fois en `bounds_only`. Les comptes `strict` sont : 627 `relation_missed` et 8 `orientation_inverted`. Leur somme vaut 635.

Les 8 inversions : `Part-Of` 5, `Used-For` 2, `SubClass-Of` 1.

En joignant chaque relation gold unique non retrouvée aux prédictions `lr_gold_test_11.jsonl` :

| Issue de la relation gold non retrouvée | Nombre |
|---|---:|
| Prédite `no_relation` | 570 |
| Mauvais label | 57 |
| Orientation inversée | 8 |
| Total | 635 |

## Relations, entités gold, split test_ood

- F1 strict : 0.6017988552739166
- F1 bornes seules : 0.6017988552739166
- Relations gold uniques : 582
- TP / FP / FN strict : 368 / 273 / 214

| Relation | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Benchmark-For | 0.5555555555555556 | 0.8928571428571429 | 0.684931506849315 | 28 |
| Compare-With | 0.40350877192982454 | 0.42592592592592593 | 0.4144144144144144 | 54 |
| Evaluated-With | 0.6296296296296297 | 0.6938775510204082 | 0.6601941747572815 | 49 |
| Part-Of | 0.6515151515151515 | 0.38738738738738737 | 0.48587570621468923 | 111 |
| SubClass-Of | 0.72 | 0.2465753424657534 | 0.36734693877551017 | 73 |
| SubTask-Of | 0.5 | 0.5555555555555556 | 0.5263157894736842 | 9 |
| Synonym-Of | 0.7181818181818181 | 0.8876404494382022 | 0.7939698492462312 | 89 |
| Trained-With | 0.3333333333333333 | 0.5 | 0.4 | 2 |
| Used-For | 0.5166051660516605 | 0.8383233532934131 | 0.6392694063926939 | 167 |

Les F1 par relation de `test_ood` sont sans valeur statistique, surtout `SubTask-Of` (support 9) et `Trained-With` (support 2).

Inversions `strict` : 4, toutes `Part-Of`. Relations non retrouvées : 190 prédites `no_relation`, 20 mauvais label, 4 inversions, total 214.

## Pipeline CRF + LR

Les paires candidates du pipeline sont générées à partir des entités prédites par le CRF, avec la même politique intra-phrase.

| Split | Mode | Précision | Rappel | F1 |
|---|---|---:|---:|---:|
| test | pipeline strict | 0.3333333333333333 | 0.3076923076923077 | 0.32 |
| test | pipeline bornes seules | 0.34 | 0.31384615384615383 | 0.3264 |
| test_ood | pipeline strict | 0.2372093023255814 | 0.08762886597938144 | 0.12797992471769135 |
| test_ood | pipeline bornes seules | 0.24186046511627907 | 0.08934707903780069 | 0.13048933500627352 |

Écart F1 gold moins pipeline :

| Split | Écart strict | Écart bornes seules |
|---|---:|---:|
| test | 0.2465236051502145 | 0.24012360515021447 |
| test_ood | 0.47381893055622526 | 0.4713095202676431 |

Relations gold avec une extrémité hors BIO plat : 0 sur les deux splits.

L'évaluateur pipeline n'écrit pas de scores par relation. Les scores par relation ci-dessus viennent du mode entités gold.

Hypothèse : l'écart gold / pipeline vient surtout des entités manquées ou mal bornées par le CRF, puisque le classifieur de relations ne voit plus les paires gold.

## Taux de rappel par tranche de distance, split test

`distance` est le nombre de tokens strictement entre les deux spans. Les comptes portent sur les 1625 relations gold uniques, jointes à `lr_gold_test_11.jsonl`. Une relation est retrouvée si sa clé stricte figure parmi les prédictions. Les totaux recoupent `metrics.json` : 990 vrais positifs, 635 faux négatifs, rappel 0.6092307692307692.

La distance 0 n'appartient pas aux tranches demandées. Elle est rapportée à part : 10 relations gold, 8 retrouvées, rappel 0.8. L'intervalle de Wald de cette ligne sort de [0, 1] : demi-largeur 0.2479180129218246, intervalle [0.5520819870781755, 1.0479180129218246]. Avec n = 10, cet intervalle n'est pas utilisable.

| Distance | Relations gold | Retrouvées | Manquées | Taux de rappel |
|---|---:|---:|---:|---:|
| 1 | 293 | 202 | 91 | 0.689419795221843 |
| 2 | 119 | 86 | 33 | 0.7226890756302521 |
| 3-5 | 295 | 173 | 122 | 0.5864406779661017 |
| 6-10 | 346 | 198 | 148 | 0.5722543352601156 |
| 11+ | 562 | 323 | 239 | 0.5747330960854092 |

Intervalles de Wald `p ± 1.959963984540054 × √(p(1−p)/n)` :

| Distance | Demi-largeur | Intervalle à 95 % |
|---|---:|---|
| 1 | 0.052983792518867444 | [0.6364360027029756, 0.7424035877407105] |
| 2 | 0.08043292168068028 | [0.6422561539495718, 0.8031219973109324] |
| 3-5 | 0.05619763431232148 | [0.5302430436537802, 0.6426383122784232] |
| 6-10 | 0.05213116082728061 | [0.520123174432835, 0.6243854960873962] |
| 11+ | 0.040873688356200866 | [0.5338594077292084, 0.6156067844416101] |

Écarts de rappel, intervalle à 95 % de la différence :

| Comparaison | Différence | Intervalle à 95 % | 0 dans l'intervalle |
|---|---:|---|---|
| 1 moins 2 | -0.03326928040840904 | [-0.12958510029160808, 0.06304653947479001] | oui |
| 1 moins 3-5 | 0.10297911725574138 | [0.025742750355272764, 0.18021548415621] | non |
| 1 moins 6-10 | 0.11716545996172745 | [0.04283551849207344, 0.19149540143138144] | non |
| 1 moins 11+ | 0.11468669913643381 | [0.047769282348857314, 0.18160411592401032] | non |
| 2 moins 3-5 | 0.13624839766415042 | [0.03812791564132373, 0.23436887968697712] | non |
| 2 moins 6-10 | 0.1504347403701365 | [0.05458531251952152, 0.24628416822075144] | non |
| 2 moins 11+ | 0.14795597954484285 | [0.05773340315771967, 0.23817855593196602] | non |
| 3-5 moins 6-10 | 0.014186342705986066 | [-0.0624676332606995, 0.09084031867267163] | oui |
| 3-5 moins 11+ | 0.01170758188069243 | [-0.05778221954470554, 0.0811973833060904] | oui |
| 6-10 moins 11+ | -0.0024787608252936355 | [-0.06872312910697949, 0.06376560745639222] | oui |

Le rappel des distances 1 et 2 n'est pas distinguable à 95 %. Les distances 1 et 2 sont au-dessus de 3-5, 6-10 et 11+, hors marge. Les écarts entre 3-5, 6-10 et 11+ restent dans la marge : on n'en tire pas de baisse monotone au-delà de 5 tokens.

Hypothèse : au-delà de 2 tokens, le TF-IDF des tokens intermédiaires capture moins bien le lien. Cette hypothèse n'est pas établie par les seuls taux. Elle n'explique pas pourquoi 3-5, 6-10 et 11+ ne se séparent pas.

## Taux de rappel par tranche de distance, split test_ood

582 relations gold uniques, 368 retrouvées, 214 manquées, rappel 0.6323024054982818. Distance 0 : 4 relations, 1 retrouvée. Avec n = 4, l'intervalle de Wald sort de [0, 1] et n'est pas utilisable.

| Distance | Relations gold | Retrouvées | Manquées | Taux de rappel | Intervalle de Wald à 95 % |
|---|---:|---:|---:|---:|---|
| 1 | 155 | 123 | 32 | 0.7935483870967742 | [0.7298280464814689, 0.8572687277120795] |
| 2 | 51 | 30 | 21 | 0.5882352941176471 | [0.45316398732870156, 0.7233066009065926] |
| 3-5 | 100 | 66 | 34 | 0.66 | [0.5671547869104842, 0.7528452130895159] |
| 6-10 | 111 | 73 | 38 | 0.6576576576576577 | [0.5693869006281341, 0.7459284146871813] |
| 11+ | 161 | 75 | 86 | 0.4658385093167702 | [0.38878558348216297, 0.5428914351513774] |

Sur `test_ood`, la distance 1 est au-dessus de 2, 3-5, 6-10 et 11+ hors marge. Les écarts 2 contre 3-5, 2 contre 6-10, 2 contre 11+ et 3-5 contre 6-10 restent dans la marge. 3-5 et 6-10 sont au-dessus de 11+ hors marge. Ces comparaisons restent fragiles : le split n'a que 6 documents.

## Effet des relations symétriques

`Compare-With` et `Synonym-Of` sont évaluées avec une clé non orientée. Une relation est retrouvée dès qu'une orientation porte le bon label.

### Split test

| Famille | Relations gold | Retrouvées | Rappel | Intervalle de Wald à 95 % |
|---|---:|---:|---:|---|
| Symétriques | 284 | 177 | 0.6232394366197183 | [0.566882276186667, 0.6795965970527695] |
| Orientées | 1341 | 813 | 0.6062639821029083 | [0.5801142551593994, 0.6324137090464172] |

Écart de rappel symétriques moins orientées : 0.01697545451680993, intervalle [-0.045152942785041894, 0.07910385181866175]. L'écart est dans la marge : on ne conclut pas que les relations symétriques sont mieux retrouvées.

Parmi les 284 relations symétriques gold : 167 ont les deux orientations prédites, 10 une seule, 107 aucune.

`Synonym-Of` a un rappel 0.8235294117647058 (support 170) et `Compare-With` un rappel 0.32456140350877194 (support 114). Le regroupement « symétrique » masque cet écart interne.

Hypothèse : la clé non orientée aide surtout `Synonym-Of`, souvent prédite dans les deux sens. Hypothèse : `Compare-With` reste difficile parce que beaucoup de paires gold sont prédites `no_relation`, y compris à grande distance.

### Split test_ood

| Famille | Relations gold | Retrouvées | Rappel | Intervalle de Wald à 95 % |
|---|---:|---:|---:|---|
| Symétriques | 143 | 102 | 0.7132867132867133 | [0.6391666043296151, 0.7874068222438115] |
| Orientées | 439 | 266 | 0.6059225512528473 | [0.5602121345355318, 0.6516329679701629] |

Écart : 0.107364162033866, intervalle [0.020282403046792533, 0.1944459210209395]. Hors marge sur ce petit split. Parmi les 143 relations symétriques : 98 deux orientations, 4 une seule, 41 aucune. Cette comparaison n'est pas transposée à `test`.

## Écart de domaine, scores globaux

| Système | Mode | Score | test | test_ood |
|---|---|---|---:|---:|
| CRF | NER flat F1 | F1 | 0.6993865030674846 | 0.4926656550328782 |
| CRF | NER flat | Précision | 0.7471087124132614 | 0.7140762463343109 |
| CRF | NER flat | Rappel | 0.6573948439620081 | 0.37606177606177604 |
| LR | gold strict | F1 | 0.5665236051502145 | 0.6017988552739166 |
| LR | gold strict | Précision | 0.5294117647058824 | 0.5741029641185648 |
| LR | gold strict | Rappel | 0.6092307692307692 | 0.6323024054982818 |
| LR | pipeline strict | F1 | 0.32 | 0.12797992471769135 |
| LR | pipeline strict | Précision | 0.3333333333333333 | 0.2372093023255814 |
| LR | pipeline strict | Rappel | 0.3076923076923077 | 0.08762886597938144 |

Écarts `test` moins `test_ood`, intervalles de Wald à 95 % sur les proportions :

| Proportion | Différence | Intervalle à 95 % | 0 dans l'intervalle |
|---|---:|---|---|
| Rappel NER | 0.28133306790023205 | [0.24987649788965094, 0.31278963791081316] | non |
| Précision NER | 0.033032466078950495 | [-0.004780505350985023, 0.07084543750888601] | oui |
| Rappel RE gold | -0.02307163626751252 | [-0.068868641715605, 0.022725369180579963] | oui |
| Précision RE gold | -0.0446911994126824 | [-0.08915587361270204, -0.0002265252126627676] | non |
| Rappel RE pipeline | 0.22006344171292627 | [0.18794997979180597, 0.25217690363404655] | non |

Le rappel NER et le rappel pipeline sont plus bas sur `test_ood`, hors marge. La précision NER et le rappel RE gold ne se distinguent pas à 95 %. La précision RE gold est plus haute sur `test_ood`, hors marge, de justesse. On ne convertit pas ces écarts de proportions en conclusion sur le F1, faute d'intervalle de Wald pour le F1.

Hypothèse : le CRF perd surtout du rappel sur `test_ood`, ce qui tire le pipeline vers le bas même lorsque le classifieur gold reste comparable. Hypothèse : le vocabulaire OOD est moins bien couvert par les n-grammes et les formes vues en train. Les formes suivantes figurent dans les phrases `test_ood` déjà citées plus haut dans cette note, prises dans l'ordre du fichier : `GxVAEs` dans `scier/test_ood/aaai2024-2-926bf31bca7abc67/0`, `GemNet-OC` dans `scier/test_ood/ICLR2024-AI4Material/8`, `3DMatch` dans `scier/test_ood/CVPR2023/4`.
