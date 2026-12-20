# Résultats finaux des baselines SciERC et SciER

Les valeurs de ce document sont copiées des `metrics.json` d'évaluation. Aucun chiffre n'est arrondi. Chaque tableau indique le fichier d'origine.

## Métrique NER

Le décodeur d'évaluation est IOB2 strict, contrôlé contre `seqeval` avec `mode="strict"` et le schéma `IOB2`. Un fragment `I-X` sans `B-X` cohérent est ignoré : il ne devient pas un faux positif, et l'entité gold correspondante reste manquée. Cette règle est plus stricte que le comportement par défaut de `seqeval`, qui n'est pas le mode utilisé ici.

## SciERC

### Hyperparamètres et graines

Gel final : `artifacts/models/frozen_baselines.json`, `2026-12-19T23:48:20.283461+00:00`.

- CRF : `c1=0.0`, `c2=0.1`, `max_iterations=100`. F1 `dev` `0.5374507227332457` dans `artifacts/models/crf/dev_report_flat/metrics.json`.
- LR : `negative_ratio: null`, `C: 1.0`, `class_weight: "balanced"`, `rejection_threshold: 0.5`. F1 `dev` `0.4435564435564435` dans `artifacts/models/logistic_regression/dev_report_gold_11/metrics.json` ; les graines 22 et 33 donnent le même F1 dans `dev_report_gold_22/metrics.json` et `dev_report_gold_33/metrics.json`. Écart-type `0.0` dans `artifacts/models/logistic_regression/MANIFEST.json`.
- Graines LR : `11`, `22`, `33`.
- SHA-256 CRF : `5f1e07bbe40287b3358a12a6df07a1d4f0f50fb98c1a396bbd63c9ca522579e0`.
- SHA-256 LR : graine 11 `26e664d3ec3ccbf7235f2de187305cb0a41d9dc3d2391366ae489a2ea80c49a3`, graine 22 `3c02a31d7aea0e4ea6af0426235f6c5b92516c76cca03303dd83e3c9f85db93d`, graine 33 `844a394d9b91c1b91a5093eb474adb0550f21770490230e12cf4e3e96c8d9649`.

### Plafonds de rappel

Source : `data/processed/scierc/v1/ner/MANIFEST.json`.

| Split | Entités canoniques | Entités BIO | Entités retirées |
|---|---:|---:|---:|
| train | 5598 | 5537 | 61 |
| dev | 811 | 804 | 7 |
| test | 1685 | 1665 | 20 |

Le plafond `test` vérité complète est écrit dans `artifacts/metrics/baselines/crf_test_full/metrics.json` : `0.9881305637982196`.

### NER CRF, split test, seconde lecture

`--truth flat` : `artifacts/metrics/baselines/crf_test_flat/metrics.json`.

| Vérité | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| flat | 0.5390835579514824 | 0.4804804804804805 | 0.5080978088281994 | 800 | 684 | 865 |

`--truth full` : `artifacts/metrics/baselines/crf_test_full/metrics.json`.

| Vérité | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| full | 0.5417789757412399 | 0.4771513353115727 | 0.5074155885137268 | 804 | 680 | 881 |

Par type, vérité plate, même fichier `artifacts/metrics/baselines/crf_test_flat/metrics.json` :

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Generic | 0.6666666666666666 | 0.6108786610878661 | 0.6375545851528385 | 239 |
| Material | 0.5039370078740157 | 0.4129032258064516 | 0.4539007092198582 | 155 |
| Method | 0.5783132530120482 | 0.5633802816901409 | 0.5707491082045184 | 426 |
| Metric | 0.5306122448979592 | 0.36619718309859156 | 0.43333333333333335 | 71 |
| OtherScientificTerm | 0.48299319727891155 | 0.416015625 | 0.44700944386149005 | 512 |
| Task | 0.47639484978540775 | 0.42366412213740456 | 0.44848484848484854 | 262 |

Par type, vérité complète, `artifacts/metrics/baselines/crf_test_full/metrics.json` :

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Generic | 0.6666666666666666 | 0.6058091286307054 | 0.6347826086956522 | 241 |
| Material | 0.5118110236220472 | 0.41139240506329117 | 0.456140350877193 | 158 |
| Method | 0.5831325301204819 | 0.5627906976744186 | 0.5727810650887574 | 430 |
| Metric | 0.5306122448979592 | 0.36619718309859156 | 0.43333333333333335 | 71 |
| OtherScientificTerm | 0.4852607709750567 | 0.4099616858237548 | 0.4444444444444445 | 522 |
| Task | 0.47639484978540775 | 0.4220532319391635 | 0.4475806451612903 | 263 |

### Relations LR, split test, seconde lecture, graine 11

Gold : `artifacts/metrics/baselines/lr_gold_test_11/metrics.json`. Pipeline : `artifacts/metrics/baselines/lr_pipeline_test_11/metrics.json`.

| Mode | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| gold strict | 0.40190146931719967 | 0.47741273100616016 | 0.43641482871891135 | 465 | 692 | 509 |
| gold bornes seules | 0.40190146931719967 | 0.47741273100616016 | 0.43641482871891135 | 465 | 692 | 509 |
| pipeline strict | 0.13797169811320756 | 0.12012320328542095 | 0.12843029637760703 | 117 | 731 | 857 |
| pipeline bornes seules | 0.20047169811320756 | 0.17453798767967146 | 0.18660812294182216 | 170 | 678 | 804 |

Écart F1 gold moins pipeline, fichier pipeline : strict `0.3079845323413043`, bornes seules `0.2498067057770892`. Relations gold dont une extrémité est hors BIO plat : 8.

Les graines `22` et `33` donnent les mêmes F1 gold et pipeline : `artifacts/metrics/baselines/lr_gold_test_22/metrics.json`, `artifacts/metrics/baselines/lr_gold_test_33/metrics.json`, `artifacts/metrics/baselines/lr_pipeline_test_22/metrics.json`, `artifacts/metrics/baselines/lr_pipeline_test_33/metrics.json`.

Par relation, mode gold strict, `artifacts/metrics/baselines/lr_gold_test_11/metrics.json` :

| Relation | Précision | Rappel | F1 |
|---|---:|---:|---:|
| COMPARE | 0.5116279069767442 | 0.5789473684210527 | 0.5432098765432098 |
| CONJUNCTION | 0.562874251497006 | 0.7642276422764228 | 0.6482758620689655 |
| EVALUATE-FOR | 0.26244343891402716 | 0.6373626373626373 | 0.3717948717948718 |
| FEATURE-OF | 0.25 | 0.3728813559322034 | 0.29931972789115646 |
| HYPONYM-OF | 0.5555555555555556 | 0.373134328358209 | 0.4464285714285715 |
| PART-OF | 0.3888888888888889 | 0.1111111111111111 | 0.1728395061728395 |
| USED-FOR | 0.4121739130434783 | 0.4446529080675422 | 0.4277978339350181 |

## SciER

### Hyperparamètres et graines

Gel : `artifacts/models/frozen_scier.json`, commit `8a836b445eff37b300faa51a947151153b15107f`, `2026-12-20T17:24:44.601775+00:00`.

- CRF gelé à `2026-12-20T01:12:01.717660+00:00` : `c1=0.05`, `c2=0.3`, `max_iterations=200`, F1 `dev` `0.7799625468164795` dans `artifacts/models/scier/crf/dev_report_flat/metrics.json`.
- LR gelée à `2026-12-20T17:12:49.503668+00:00` : `negative_ratio: null`, `C: 10.0`, `class_weight: "balanced"`, `rejection_threshold: 0.7`, F1 `dev` `0.5498489425981873` dans `artifacts/models/scier/logistic_regression/dev_report_gold_11/metrics.json`. Écart-type `0.0` dans `artifacts/models/scier/logistic_regression/MANIFEST.json`.
- Graines LR : `11`, `22`, `33`.
- SHA-256 CRF : `d30eef08b3099ad5467151eb30db779e09bf99c91904c1b781ac90ee3424ef51`.
- SHA-256 LR : graine 11 `bc63127d7ad0313b636eb24d8f35fa3d1c83a4f3a5ad93bf1d987467fde5a901`, graine 22 `e82df7d19223b8ab7520bb13668a0b911b21ef12657ed116a23282b7cfef16fa`, graine 33 `6ce8a406f1dfc39d0b21467608e7e4fa425bcf014fb825b9a2b1daf6fad98d81`.

### Plafonds de rappel

NER, `data/processed/scier/v1/ner/MANIFEST.json` : `1.0` sur train, dev, test et `test_ood` (`18041/18041`, `2234/2234`, `2948/2948`, `1295/1295`). Les fichiers `artifacts/metrics/baselines_scier/crf_test_full/metrics.json` et `artifacts/metrics/baselines_scier/crf_test_ood_full/metrics.json` reportent aussi `full_truth_recall_ceiling` `1.0`.

RE, gold des paires après doublons et conflits, `data/processed/scier/v1/relations/MANIFEST.json` : `8736/8743` en train, `1129/1132` en dev, `1625/1626` en test, `582/582` en `test_ood`.

### NER CRF, split test

`--truth flat` et `--truth full` donnent les mêmes scores. Sources : `artifacts/metrics/baselines_scier/crf_test_flat/metrics.json` et `artifacts/metrics/baselines_scier/crf_test_full/metrics.json`.

| Vérité | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| flat | 0.7471087124132614 | 0.6573948439620081 | 0.6993865030674846 | 1938 | 656 | 1010 |
| full | 0.7471087124132614 | 0.6573948439620081 | 0.6993865030674846 | 1938 | 656 | 1010 |

Par type, `artifacts/metrics/baselines_scier/crf_test_flat/metrics.json` :

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Dataset | 0.7727272727272727 | 0.4594594594594595 | 0.576271186440678 | 370 |
| Method | 0.7508269018743109 | 0.7206349206349206 | 0.7354211663066954 | 1890 |
| Task | 0.725 | 0.5901162790697675 | 0.6506410256410257 | 688 |

### Relations LR, split test, graine 11

Gold : `artifacts/metrics/baselines_scier/lr_gold_test_11/metrics.json`. Pipeline : `artifacts/metrics/baselines_scier/lr_pipeline_test_11/metrics.json`.

| Mode | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| gold strict | 0.5294117647058824 | 0.6092307692307692 | 0.5665236051502145 | 990 | 880 | 635 |
| gold bornes seules | 0.5294117647058824 | 0.6092307692307692 | 0.5665236051502145 | 990 | 880 | 635 |
| pipeline strict | 0.3333333333333333 | 0.3076923076923077 | 0.32 | 500 | 1000 | 1125 |
| pipeline bornes seules | 0.34 | 0.31384615384615383 | 0.3264 | 510 | 990 | 1115 |

Les graines `22` et `33` donnent le même F1 gold : `artifacts/metrics/baselines_scier/lr_gold_test_22/metrics.json` et `artifacts/metrics/baselines_scier/lr_gold_test_33/metrics.json`.

Par relation, mode gold strict, `artifacts/metrics/baselines_scier/lr_gold_test_11/metrics.json` :

| Relation | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Benchmark-For | 0.5942028985507246 | 0.9647058823529412 | 0.7354260089686098 |
| Compare-With | 0.40217391304347827 | 0.32456140350877194 | 0.3592233009708738 |
| Evaluated-With | 0.5548387096774193 | 0.6564885496183206 | 0.6013986013986015 |
| Part-Of | 0.36507936507936506 | 0.3026315789473684 | 0.33093525179856115 |
| SubClass-Of | 0.6172839506172839 | 0.2840909090909091 | 0.3891050583657588 |
| SubTask-Of | 0.421875 | 0.4153846153846154 | 0.4186046511627907 |
| Synonym-Of | 0.5054151624548736 | 0.8235294117647058 | 0.6263982102908278 |
| Trained-With | 0.5365853658536586 | 0.6285714285714286 | 0.5789473684210527 |
| Used-For | 0.5896103896103896 | 0.8330275229357799 | 0.6904942965779468 |

### NER CRF, split test_ood

`--truth flat` et `--truth full` donnent les mêmes scores. Sources : `artifacts/metrics/baselines_scier/crf_test_ood_flat/metrics.json` et `artifacts/metrics/baselines_scier/crf_test_ood_full/metrics.json`.

| Vérité | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| flat | 0.7140762463343109 | 0.37606177606177604 | 0.4926656550328782 | 487 | 195 | 808 |
| full | 0.7140762463343109 | 0.37606177606177604 | 0.4926656550328782 | 487 | 195 | 808 |

Par type, `artifacts/metrics/baselines_scier/crf_test_ood_flat/metrics.json` :

| Type | Précision | Rappel | F1 | Support TP+FN |
|---|---:|---:|---:|---:|
| Dataset | 0.36585365853658536 | 0.3614457831325301 | 0.36363636363636365 | 83 |
| Method | 0.7932960893854749 | 0.41846758349705304 | 0.5479099678456593 | 1018 |
| Task | 0.49206349206349204 | 0.15979381443298968 | 0.2412451361867704 | 194 |

`test_ood` compte 6 documents : les F1 par classe y sont sans valeur statistique.

### Relations LR, split test_ood, graine 11

Gold : `artifacts/metrics/baselines_scier/lr_gold_test_ood_11/metrics.json`. Pipeline : `artifacts/metrics/baselines_scier/lr_pipeline_test_ood_11/metrics.json`.

| Mode | Précision | Rappel | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| gold strict | 0.5741029641185648 | 0.6323024054982818 | 0.6017988552739166 | 368 | 273 | 214 |
| gold bornes seules | 0.5741029641185648 | 0.6323024054982818 | 0.6017988552739166 | 368 | 273 | 214 |
| pipeline strict | 0.2372093023255814 | 0.08762886597938144 | 0.12797992471769135 | 51 | 164 | 531 |
| pipeline bornes seules | 0.24186046511627907 | 0.08934707903780069 | 0.13048933500627352 | 52 | 163 | 530 |

Par relation, mode gold strict, `artifacts/metrics/baselines_scier/lr_gold_test_ood_11/metrics.json` :

| Relation | Précision | Rappel | F1 |
|---|---:|---:|---:|
| Benchmark-For | 0.5555555555555556 | 0.8928571428571429 | 0.684931506849315 |
| Compare-With | 0.40350877192982454 | 0.42592592592592593 | 0.4144144144144144 |
| Evaluated-With | 0.6296296296296297 | 0.6938775510204082 | 0.6601941747572815 |
| Part-Of | 0.6515151515151515 | 0.38738738738738737 | 0.48587570621468923 |
| SubClass-Of | 0.72 | 0.2465753424657534 | 0.36734693877551017 |
| SubTask-Of | 0.5 | 0.5555555555555556 | 0.5263157894736842 |
| Synonym-Of | 0.7181818181818181 | 0.8876404494382022 | 0.7939698492462312 |
| Trained-With | 0.3333333333333333 | 0.5 | 0.4 |
| Used-For | 0.5166051660516605 | 0.8383233532934131 | 0.6392694063926939 |

## Écarts au protocole

### Double lecture du test SciERC

Le split `test` SciERC a été lu deux fois. Les fichiers de la première lecture n'ont pas été supprimés.

Première lecture, après le premier gel :

- NER CRF, `artifacts/models/crf/test_report/metrics.json`, `2026-12-19T22:36:43.055944+00:00` : précision `0.5442779291553134`, rappel `0.4798798798798799`, F1 `0.5100542610916055`, TP/FP/FN `799/669/866`.
- RE LR graine 11, `artifacts/models/logistic_regression/test_report_11/metrics.json`, `2026-12-19T22:43:13.885185+00:00` : précision `0.38078902229845624`, rappel `0.45585215605749485`, F1 strict `0.41495327102803736`, TP/FP/FN `444/722/530`.

Seconde lecture, après le gel final, fichiers sous `artifacts/metrics/baselines/` : NER `2026-12-19T23:50:55.008582+00:00`, RE gold `2026-12-19T23:51:00.945036+00:00`.

- NER CRF flat, `artifacts/metrics/baselines/crf_test_flat/metrics.json` : précision `0.5390835579514824`, rappel `0.4804804804804805`, F1 `0.5080978088281994`, TP/FP/FN `800/684/865`.
- RE LR gold graine 11, `artifacts/metrics/baselines/lr_gold_test_11/metrics.json` : précision `0.40190146931719967`, rappel `0.47741273100616016`, F1 strict `0.43641482871891135`, TP/FP/FN `465/692/509`.

Les tableaux SciERC ci-dessus sont ceux de cette seconde lecture, qui a aussi produit `--truth full`, le pipeline et les trois graines.

### Grilles au bord

- SciERC : `C: 1.0` et `rejection_threshold: 0.5` sont les bornes hautes de `{0.5, 1.0}` et `{0.0, 0.5}`.
- SciER : CRF `c2=0.3` et `max_iterations=200` sont les bornes hautes de `{0.01, 0.1, 0.3}` et `{100, 200}` ; LR `C: 10.0` et `rejection_threshold: 0.7` sont les bornes hautes de `{0.5, 1.0, 2.0, 5.0, 10.0}` et `{0.0, 0.3, 0.5, 0.7}`.
- La grille n'a pas été élargie après lecture de `test`.

### Graines sans effet quand `negative_ratio` vaut `null`

Avec `negative_ratio: null`, aucun sous-échantillonnage n'a lieu : les graines `11`, `22` et `33` produisent le même F1. SciERC gold strict `0.43641482871891135` dans `lr_gold_test_11`, `lr_gold_test_22` et `lr_gold_test_33`. SciER gold strict `0.5665236051502145` dans `lr_gold_test_11`, `lr_gold_test_22` et `lr_gold_test_33`.

### Lecture unique SciER

`artifacts/models/test_reads.log` contient quatre lignes, chacune avec `allow_reread: false`. Chaque fichier `test` et `test_ood` a été lu une seule fois :

- `2026-12-20T17:26:30.117054+00:00` `test` NER SHA-256 `52459f764b07dfb67725b4bc85b556129b522147d494d31fc998bab811d2b0ff`
- `2026-12-20T17:26:30.131222+00:00` `test` relations SHA-256 `fac8257844ceb6afc096ce8b90c20cf02e715678030778b0c2c0ac9ce8436cf7`
- `2026-12-20T17:28:03.550945+00:00` `test_ood` NER SHA-256 `06d175cfd760712afc03dd6dd6061626423aa2e83380f912c7800523bd9d17ca`
- `2026-12-20T17:28:03.565055+00:00` `test_ood` relations SHA-256 `dce6d89e30bff186b2e45aa1034913e68296483c7e10e532faad2aa0f0ecb2b7`

`test_ood` n'est pas fusionné avec `test`.
