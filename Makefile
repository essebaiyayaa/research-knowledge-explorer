.PHONY: prepare-scierc prepare-scier train-crf train-re evaluate ingest-pdf test demo

prepare-scierc:
	python -m rke.cli prepare-scierc

prepare-scier:
	python -m rke.cli prepare-scier

train-crf:
	python -m rke.cli train-crf

train-re:
	python -m rke.cli train-re

evaluate:
	python -m rke.cli evaluate

ingest-pdf:
	python -m rke.cli ingest-pdf

test:
	python -m pytest

demo:
	python -m rke.cli evaluate --demo --config configs/demo.json
