# Politique de candidats SciERC v1 et SciER v1

Les fichiers `data/processed/scierc/v1/relations/{train,dev,test}.jsonl` sont construits depuis les entités canoniques de `data/interim/scierc/`. Ils conservent donc toutes les entités, y compris les 88 entités imbriquées retirées seulement du BIO.

- Les candidats sont intra-phrase uniquement.
- Pour une phrase ayant `n` entités, toutes les `n × (n−1)` paires ordonnées d'entités distinctes sont écrites.
- Les relations sont orientées. Une relation gold `A L B` rend positive la paire `(A, B)` ; la paire inverse est `no_relation` sauf relation gold explicite dans ce sens.
- `COMPARE` et `CONJUNCTION` sont symétriques : les deux orientations portent le même label. Elles ne sont pas dupliquées si le corpus les annote déjà dans les deux sens.
- Les doublons exacts `(head_entity_id, tail_entity_id, label)` sont dédoublonnés de façon déterministe, en gardant l'identifiant de relation gold lexicalement le plus petit. Les JSONL canoniques ne sont pas modifiés.
- Une paire dont les spans se recouvrent est conservée avec `spans_overlap: true`.
- `distance` est le nombre de tokens strictement entre les deux spans : `max(0, début_droit − fin_gauche)`. Elle vaut `0` pour des spans adjacents ou recouvrants. `tokens_between` est la tranche correspondante, ou une liste vide en cas de recouvrement.
- `no_relation` existe seulement dans les fichiers de paires. Tous les négatifs sont conservés dans train, dev et test. Le paramètre `negative_ratio` et `negative_sampling_seed` de `configs/models/baselines.json` ne s'appliquent qu'à l'entraînement de la baseline, à la phase 6.
- Ratio retenu pour la baseline LR SciERC, réglé sur dev uniquement : `negative_ratio: null` (tous les négatifs de train). Les graines `11`, `22` et `33` restent déclarées ; avec tous les négatifs, le sous-échantillonnage n'est pas appliqué. Ce choix ne modifie pas la politique de candidats.

## SciER v1

Les fichiers `data/processed/scier/v1/relations/{train,dev,test,test_ood}.jsonl` suivent la même politique intra-phrase. `test_ood` reste séparé de `test`. Toutes les entités canoniques sont candidates, car le BIO SciER est complet.

- `Compare-With` et `Synonym-Of` sont symétriques : les deux orientations portent le même label.
- Les labels gardent la casse du corpus, par exemple `Part-Of` et `Used-For`.
- Les doublons exacts gardent le plus petit `relation_id` lexicographique.
- Si une même paire orientée porte deux labels distincts, seul le plus petit `relation_id` lexicographique entre dans les paires. L'interim canonique conserve les deux relations.
- Tous les négatifs sont conservés dans `train`, `dev`, `test` et `test_ood`.
