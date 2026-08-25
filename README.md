# Fraud Red-Team / Blue-Team System

> Adversarial fraud simulation and detection platform built for the Mastercard Innovation Challenge.

## Architecture

| Layer | Purpose |
|-------|---------|
| **Red Team** (`backend/engines/`) | 5 attack-generation engines that synthesise realistic fraud vectors |
| **Blue Team** (`backend/defense/`) | 5 detection lanes + orchestrator that score and triage transactions |
| **Closed Loop** (`backend/closed_loop/`) | Adversarial feedback loop that continuously hardens both sides |
| **API** (`backend/api/`) | FastAPI service exposing the system over HTTP |
| **Frontend** (`frontend/`) | React + TypeScript dashboard (Vite + Tailwind) |

## Quick Start

```bash
# one-time setup (creates venv, installs deps, scaffolds frontend)
make setup

# run the API server (uvicorn on :8000)
make run-api

# run the frontend dev server (vite on :5173)
make run-frontend

# run the test suite
make test
```

## Project Layout

```
backend/
  engines/          – attack generation engines
  defense/          – detection lanes + orchestrator
  closed_loop/      – adversarial feedback loop
  api/              – FastAPI application
  schemas/          – shared Pydantic models
  config/           – vectors.yaml & runtime config
  data/             – datasets (git-ignored)
  models/           – trained model artifacts (git-ignored)
  tests/            – pytest test suite
frontend/           – Vite + React + TypeScript + Tailwind
```

## License

TBD
