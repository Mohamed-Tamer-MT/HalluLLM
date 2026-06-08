faithfulness-verifier
=====================

Production Python scaffold for detecting and localizing hallucinations in LLM outputs.

The project is configured as a 12-factor service: runtime configuration comes from
environment variables, with `.env.example` documenting the required keys. Replace the
placeholder secrets before running any service.

Quick start
-----------

```bash
cp .env.example .env
poetry install
ENV_FILE=.env docker compose --env-file .env up --build
```

Useful commands
---------------

```bash
make install
make dev
make test
make lint
ENV_FILE=.env make docker-up
make migrate
```
