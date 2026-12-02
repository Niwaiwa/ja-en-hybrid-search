PYTHON ?= python3
CONFIG ?= config/sample.yaml

.DEFAULT_GOAL := help

.PHONY: help install install-dev install-models install-eval install-api up down index eval sample analyze serve loadtest test lint

help:
	@echo "Targets:"
	@echo "  install-dev    unit-test dependencies (no model downloads)"
	@echo "  install        core package only"
	@echo "  install-models sentence-transformers for BGE-M3, EmbeddingGemma, and the reranker"
	@echo "  install-eval   pyarrow for the JQaRA parquet download"
	@echo "  install-api    FastAPI and Locust"
	@echo "  up / down      docker compose (OpenSearch + Sudachi)"
	@echo "  index          index CONFIG (default config/sample.yaml)"
	@echo "  eval           evaluate CONFIG"
	@echo "  sample         index + eval the committed sample"
	@echo "  analyze        Sudachi/_analyze smoke check"
	@echo "  serve          search API on :8000"
	@echo "  loadtest       headless Locust ramp against the API"
	@echo "  test / lint    unit tests and ruff (CI entry points)"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

install-models:
	$(PYTHON) -m pip install -e ".[models]"

install-eval:
	$(PYTHON) -m pip install -e ".[eval]"

install-api:
	$(PYTHON) -m pip install -e ".[api,load]"

up:
	docker compose up --build --wait

down:
	docker compose down

index:
	$(PYTHON) -m hybrid_search index --config $(CONFIG) --recreate

eval:
	$(PYTHON) -m hybrid_search eval --config $(CONFIG)

sample: index eval

analyze:
	$(PYTHON) -m hybrid_search analyze --config $(CONFIG) --text "関西国際空港で検索する" --lang ja

serve:
	$(PYTHON) -m hybrid_search serve --config $(CONFIG) --host 127.0.0.1 --port 8000

loadtest:
	locust -f locust/locustfile.py --headless --host http://localhost:8000

test:
	$(PYTHON) -m pytest -m "not integration"

lint:
	ruff check .
	ruff format --check .
