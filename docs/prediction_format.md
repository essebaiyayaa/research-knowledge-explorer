# Formats de prédiction pour l'évaluation commune

Toutes les jointures utilisent uniquement les identifiants stables. Ne jamais joindre par position dans un fichier, texte reconstruit ou numéro de ligne. Les schémas sont `schemas/ner_prediction.json` et `schemas/re_pair_prediction.json`; les entités et relations du pipeline suivent les schémas canoniques déjà versionnés.

## NER

Une ligne JSONL correspond à une phrase gold et possède `example_id`, `model_name`, `model_version` et `seed` facultatif. `bio_tags` contient exactement une étiquette par token du corpus. Amos aligne les sous-tokens avant écriture : `-100` est interdit dans ce fichier.

```json
{"example_id":"synthetic/dev/paper-1/0","bio_tags":["B-Method","I-Method","O"],"model_name":"scibert","model_version":"1","seed":42}
```

À la place de `bio_tags`, il est possible de fournir `entities`, avec `token_start`, `token_end`, `type` et `score`. Si les deux sont fournis, `bio_tags` est prioritaire mais les spans décodés et la liste doivent être exactement identiques, sinon l'évaluation échoue.

```json
{"example_id":"synthetic/dev/paper-1/0","entities":[{"token_start":0,"token_end":2,"type":"Method","score":0.91}],"model_name":"scibert","model_version":"1"}
```

## RE sur entités gold

Une ligne correspond à une paire gold identifiée par `pair_id`. Un `pair_id` absent est traité comme `no_relation`; un `pair_id` inconnu bloque l'évaluation. Le label est un label du corpus ou `no_relation`.

```json
{"pair_id":"synthetic/dev/paper-1/0#p0-1","label":"USED-FOR","score":0.82,"model_name":"scibert-re","model_version":"1","seed":42}
```

## RE pipeline

Fournir `--pred-entities` avec des `entity_record` prédits (`is_gold: false`, score et identité de modèle non nuls) et `--pred-relations` avec des `relation_record` prédits. Les extrémités de chaque relation référencent des `entity_id` prédits. Une relation sous `--min-score`, ou dont une extrémité est filtrée, est ignorée.

## Comment vérifier ton fichier avant l'entraînement complet

Les fixtures entièrement synthétiques sont dans `tests/fixtures/predictions/`; elles ne contiennent aucune phrase SciERC. Exécuter depuis la racine :

```bash
python -m rke.cli evaluate ner --gold tests/fixtures/predictions/ner_gold.jsonl --pred tests/fixtures/predictions/ner_valid.jsonl --out artifacts/fixture_ner
python -m rke.cli evaluate re --mode gold --gold tests/fixtures/predictions/re_gold_pairs.jsonl --pred tests/fixtures/predictions/re_valid.jsonl --out artifacts/fixture_re
python -m rke.cli evaluate re --mode pipeline --gold tests/fixtures/predictions/re_gold_pairs.jsonl --pred-entities tests/fixtures/predictions/pipeline_entities_valid.jsonl --pred-relations tests/fixtures/predictions/pipeline_relations_valid.jsonl --out artifacts/fixture_pipeline
```

Les fichiers `*_invalid_*.jsonl` illustrent les erreurs bloquantes : identifiant inconnu, longueur BIO invalide, doublon contradictoire et label de relation inconnu (ce dernier est signalé comme faux positif mais ne bloque pas le calcul).
