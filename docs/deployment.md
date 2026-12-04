# Deployment Guide

## Docker Container
The production container builds from `python:3.12-slim` with pinned dependencies from `requirements.txt` and drops root privileges to `appuser`.
A built-in `HEALTHCHECK` probes `GET /health` on port `8000` to verify the service is ready and serving indexed chunks.

## Local Launch with Docker Compose
Set `DEV_DOCS_API_KEY` and `GEMINI_API_KEY` (or `MOCK_LLM=1` for offline testing) in `.env` and run `docker compose up --build`.
Swagger UI is available at `http://localhost:8000/docs`, where you can click **Authorize** to supply `X-API-Key` and test `POST /ingest` and `POST /query`.

## Continuous Integration
GitHub Actions CI runs `pytest`, `ruff`, `mypy`, `pip-audit`, `trivy` (vulnerability and secret scanning), and `gitleaks` on every push to `main`.
