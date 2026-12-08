VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: install dev test lint fmt services up down integration

install:
	python3 -m venv $(VENV) && $(PY) -m pip install -U pip && $(PY) -m pip install -e "backend[dev]"

dev:  ## API with in-memory backends, no external services
	cd backend && ../$(PY) -m uvicorn app.main:app --reload

test:
	cd backend && ../$(PY) -m pytest -q

integration:  ## needs `make services`
	cd backend && RAG_INTEGRATION=1 ../$(PY) -m pytest -q -m integration

lint:
	cd backend && ../$(VENV)/bin/ruff check app tests && ../$(VENV)/bin/ruff format --check app tests

fmt:
	cd backend && ../$(VENV)/bin/ruff format app tests && ../$(VENV)/bin/ruff check --fix app tests

services:
	docker compose -f deploy/docker-compose.yml up -d postgres qdrant elasticsearch redis

up:
	docker compose -f deploy/docker-compose.yml up -d --build

down:
	docker compose -f deploy/docker-compose.yml down
