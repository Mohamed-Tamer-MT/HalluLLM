SHELL := /usr/bin/env bash

.PHONY: install dev test lint docker-up migrate

install:
	poetry install

dev:
	poetry run uvicorn api.main:app --reload --host "$${API_HOST:?API_HOST is required}" --port "$${API_PORT:?API_PORT is required}"

test:
	poetry run pytest

lint:
	poetry run ruff check .
	poetry run mypy api core pipeline storage eval config

docker-up:
	docker compose --env-file "$${ENV_FILE:?ENV_FILE is required}" up --build

migrate:
	poetry run alembic upgrade head
