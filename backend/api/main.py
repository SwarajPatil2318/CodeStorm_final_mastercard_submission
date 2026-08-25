"""FastAPI application entry-point.

Run with:
    uvicorn backend.api.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Fraud Red-Team / Blue-Team API",
    version="0.1.0",
    description="Adversarial fraud simulation and detection platform.",
)

# ── CORS (allow the Vite dev server) ─────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ─────────────────────────────────────────
@app.get("/health", tags=["meta"])
async def health() -> dict[str, str]:
    """Return a simple health-check response."""
    return {"status": "ok"}
