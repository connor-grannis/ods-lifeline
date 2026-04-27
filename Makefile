.PHONY: install lint test run-pipeline build-dataset train evaluate monitor

install:
	uv pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check src tests scripts
	mypy src

test:
	pytest

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration

run-pipeline:
	python -m lifeline run --stage all

run-stage:
	python -m lifeline run --stage $(STAGE)

split-data:
	python scripts/split_data.py

derive-features: split-data
	python scripts/derive_features.py --input data/train.csv --output data/train_features.csv
	python scripts/derive_features.py --input data/test.csv  --output data/test_features.csv
	python scripts/build_data_dictionary.py

build-dataset: split-data derive-features

train:
	python -m lifeline run --stage modeling

evaluate:
	python -m lifeline run --stage evaluation

monitor:
	python -m lifeline run --stage monitoring

docker-build:
	docker build -f infra/docker/Dockerfile -t lifeline:latest .

docker-up:
	docker compose -f infra/docker/docker-compose.yml up -d
