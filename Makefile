VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: install dev test lint fmt services up down integration bench-smoke bench bench-acme bench-acme-ml

install:
	python3 -m venv $(VENV) && $(PY) -m pip install -U pip && $(PY) -m pip install -e "backend[dev]"

dev:  ## API with in-memory backends, no external services
	cd backend && ../$(PY) -m uvicorn app.main:app --reload

test:
	cd backend && ../$(PY) -m pytest -q

integration:  ## needs `make services`
	cd backend && RAG_INTEGRATION=1 ../$(PY) -m pytest -q -m integration

lint:
	cd backend && ../$(VENV)/bin/ruff check app tests ../eval && ../$(VENV)/bin/ruff format --check app tests ../eval

fmt:
	cd backend && ../$(VENV)/bin/ruff format app tests ../eval && ../$(VENV)/bin/ruff check --fix app tests ../eval

services:
	docker compose -f deploy/docker-compose.yml up -d postgres qdrant elasticsearch redis

up:
	docker compose -f deploy/docker-compose.yml up -d --build

down:
	docker compose -f deploy/docker-compose.yml down

BENCH ?= ../EnterpriseRAG-Bench
bench-smoke:  ## offline harness check: hash embeddings, in-memory stores, 3,000 docs
	$(PY) -m eval.run_benchmark --bench-root $(BENCH) --configs eval/configs/smoke/*.yaml --corpus-size 3000

bench:  ## retrieval matrix with real embeddings (needs backend[ml])
	$(PY) -m eval.run_benchmark --bench-root $(BENCH) --corpus-size 5000 \
	  --configs eval/configs/bm25.yaml eval/configs/dense.yaml eval/configs/hybrid.yaml eval/configs/hybrid_rerank.yaml

ACME := --bench-root eval/golden/acme/docs --questions-file eval/golden/acme/questions.jsonl --corpus-size 0
bench-acme:  ## golden set on the Acme handbook, offline (hash embeddings), seconds
	$(PY) -m eval.run_benchmark $(ACME) --configs eval/configs/smoke/*.yaml

bench-acme-ml:  ## same set with real embeddings and the cross-encoder (needs backend[ml] and Hugging Face access)
	$(PY) -m eval.run_benchmark $(ACME) \
	  --configs eval/configs/bm25.yaml eval/configs/dense.yaml eval/configs/hybrid.yaml eval/configs/hybrid_rerank.yaml
