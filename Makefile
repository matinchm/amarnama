.DEFAULT_GOAL := help
COMPOSE := docker compose
-include .env
TEST_IMAGE := docker build --target test --build-arg PIP_INDEX_URL=$(PIP_INDEX_URL) -t amarnama-test .

help: ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

env: ## create .env from the example
	@test -f .env || cp .env.example .env

up: env ## build and start everything (web, worker, postgres, redis)
	$(COMPOSE) up --build -d

down: ## stop everything
	$(COMPOSE) down

logs: ## follow logs
	$(COMPOSE) logs -f web worker

migrate: ## apply migrations
	$(COMPOSE) run --rm migrate

makemigrations: ## autogenerate a migration: make makemigrations m="message"
	$(COMPOSE) run --rm web alembic revision --autogenerate -m "$(m)"

shell: ## python shell inside the web container
	$(COMPOSE) exec web python

test: ## run the test suite (separate image with dev dependencies; no database needed)
	$(TEST_IMAGE)
	docker run --rm amarnama-test

lint: ## ruff + mypy
	$(TEST_IMAGE)
	docker run --rm amarnama-test sh -c "ruff check app tests && mypy app"

.PHONY: help env up down logs migrate makemigrations shell test lint
