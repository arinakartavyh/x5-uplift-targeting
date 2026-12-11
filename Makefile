.PHONY: all data features evaluate economics test

all: data features evaluate economics

data:
	bash data/download.sh

features:
	python src/features.py --data-dir data --out data/features.parquet

evaluate:
	python src/evaluate.py --features data/features.parquet --out reports

economics:
	python src/economics.py --features data/features.parquet --out reports

test:
	python -m pytest -q tests
