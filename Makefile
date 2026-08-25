# ──────────────────────────────────────────────────────────
# Fraud Red-Team / Blue-Team — Makefile
# ──────────────────────────────────────────────────────────
SHELL   := /bin/bash
PYTHON  := python3
VENV    := .venv
PIP     := $(VENV)/bin/pip
PYTEST  := $(VENV)/bin/pytest
UVICORN := $(VENV)/bin/uvicorn

.PHONY: setup setup-backend setup-frontend test run-api run-frontend clean

# ── One-shot setup ───────────────────────────────────────
setup: setup-backend setup-frontend
	@echo "✅  Setup complete."

setup-backend:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r backend/requirements.txt
	@echo "✅  Backend virtualenv ready."

setup-frontend:
	cd frontend && npm install
	@echo "✅  Frontend dependencies installed."

# ── Test ─────────────────────────────────────────────────
test:
	$(PYTEST) -v

# ── Run ──────────────────────────────────────────────────
run-api:
	$(UVICORN) backend.api.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd frontend && npm run dev

# ── Housekeeping ─────────────────────────────────────────
clean:
	rm -rf $(VENV)
	rm -rf frontend/node_modules frontend/dist
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "🧹  Cleaned."
