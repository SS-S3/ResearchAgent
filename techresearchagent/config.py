"""Centralised configuration for TechResearchAgent.

All settings are read from environment variables (with .env support via pydantic-settings).
Import the module-level constants directly::

    from config import QUICK_MODEL, DEEP_MODEL, QDRANT_URL
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parent


class _Settings(BaseSettings):
    """Typed, validated settings with .env auto-load."""

    model_config = SettingsConfigDict(
        env_file=str(_ROOT.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Quick-mode LLM (Groq only) ────────────────────────────────────
    QUICK_API_KEY: str = Field("", description="Groq API key (used for both quick and deep mode).")
    QUICK_BASE_URL: str = Field(
        "https://api.groq.com/openai/v1",
        description="Groq OpenAI-compatible base URL.",
    )
    QUICK_MODEL: str = Field(
        "llama-3.1-8b-instant",
        description="Model name for quick-mode inference (Groq).",
    )
    QUICK_MAX_TOKENS: int = Field(
        2048,
        description="Max output tokens for quick-mode LLM calls (short, high-signal answers).",
    )

    # ── Deep-mode LLM (Groq only) ─────────────────────────────────────
    DEEP_API_KEY: str = Field(
        "",
        description="Optional override Groq API key for deep mode. Falls back to QUICK_API_KEY.",
    )
    DEEP_BASE_URL: str = Field(
        "https://api.groq.com/openai/v1",
        description="Groq OpenAI-compatible base URL for deep mode.",
    )
    DEEP_MODEL: str = Field(
        "openai/gpt-oss-120b",
        description="Model name for deep-mode inference (Groq, frontier reasoning for SLR synthesis).",
    )

    # ── LLM behaviour ─────────────────────────────────────────────────
    LLM_TEMPERATURE: float = Field(0.2, ge=0.0, le=2.0)
    LLM_TEMPERATURE_QUICK: float = Field(0.1, ge=0.0, le=2.0, description="Temperature for quick mode (crisp, deterministic).")
    LLM_TEMPERATURE_DEEP: float = Field(0.4, ge=0.0, le=2.0, description="Temperature for deep mode (creative SLR synthesis).")
    LLM_REQUEST_TIMEOUT: int = Field(180, description="Per-request timeout in seconds (deep mode can use up to ~2 min).")
    DEEP_MAX_TOKENS: int = Field(16384, description="Max output tokens for deep-mode LLM calls (SLR needs long outputs).")

    # ── Qdrant ────────────────────────────────────────────────────────
    QDRANT_URL: str = Field("http://localhost:6333", description="Qdrant server URL.")
    QDRANT_API_KEY: Optional[str] = Field(None, description="Qdrant API key (optional for local).")
    QDRANT_COLLECTION: str = Field("tech_research", description="Default collection name.")
    QDRANT_PATH: Optional[Path] = Field(
        _ROOT.parent / "checkpoints" / "qdrant_local",
        description="Local path for Qdrant storage if URL is unavailable."
    )

    # ── Embeddings ────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = Field("BAAI/bge-small-en-v1.5")
    EMBEDDING_DIM: int = Field(384, description="Dimension of embedding vectors.")

    # ── Retrieval knobs ───────────────────────────────────────────────
    RETRIEVAL_INITIAL_K: int = Field(150, description="Bulk-retrieve count for deep mode.")
    RETRIEVAL_MMR_K: int = Field(5, description="Final MMR count for quick mode.")
    RERANK_TOP_K: int = Field(50, description="Reranker target after LLM rerank in deep mode.")
    USER_SUMMARY_K: int = Field(6, description="Max past summaries to inject from memory.")

    # ── Checkpointer ──────────────────────────────────────────────────
    CHECKPOINT_PATH: Path = Field(
        _ROOT.parent / "checkpoints" / "agent.sqlite",
        description="SQLite checkpoint file path.",
    )

    # ── Per-user daily rate limits ────────────────────────────────────
    QUICK_DAILY_LIMIT: int = Field(
        15,
        description="Max quick-mode requests per user per day.",
    )
    DEEP_DAILY_LIMIT: int = Field(
        5,
        description="Max deep-mode requests per user per day.",
    )
    RATE_LIMIT_DB_PATH: Path = Field(
        _ROOT.parent / "checkpoints" / "rate_limits.sqlite",
        description="SQLite database path for per-user daily request counters.",
    )

    # ── App Settings ──────────────────────────────────────────────────
    APP_TITLE: str = Field("TechResearchAgent", description="App display name.")
    APP_DESCRIPTION: str = Field(
        "Dual-mode AI research assistant with RAG",
        description="App description.",
    )


# ── Singleton instance ────────────────────────────────────────────────
_settings = _Settings()

# Alias this module under the simple name ``config`` so that both
# ``import config`` and ``from techresearchagent import config`` return
# the same object. This mirrors what the test suite does when it inserts
# ``techresearchagent`` onto ``sys.path``.
import sys
sys.modules.setdefault("config", sys.modules.get(__name__))

# ── Module-level exports (used by the rest of the codebase) ───────────
QUICK_API_KEY: str = _settings.QUICK_API_KEY
QUICK_BASE_URL: str = _settings.QUICK_BASE_URL
QUICK_MODEL: str = _settings.QUICK_MODEL
QUICK_MAX_TOKENS: int = _settings.QUICK_MAX_TOKENS

DEEP_API_KEY: str = _settings.DEEP_API_KEY
DEEP_BASE_URL: str = _settings.DEEP_BASE_URL
DEEP_MODEL: str = _settings.DEEP_MODEL

LLM_TEMPERATURE: float = _settings.LLM_TEMPERATURE
LLM_TEMPERATURE_QUICK: float = _settings.LLM_TEMPERATURE_QUICK
LLM_TEMPERATURE_DEEP: float = _settings.LLM_TEMPERATURE_DEEP
LLM_REQUEST_TIMEOUT: int = _settings.LLM_REQUEST_TIMEOUT
DEEP_MAX_TOKENS: int = _settings.DEEP_MAX_TOKENS

QDRANT_URL: str = _settings.QDRANT_URL
QDRANT_API_KEY: Optional[str] = _settings.QDRANT_API_KEY
QDRANT_COLLECTION: str = _settings.QDRANT_COLLECTION
QDRANT_PATH: Optional[Path] = _settings.QDRANT_PATH

EMBEDDING_MODEL: str = _settings.EMBEDDING_MODEL
EMBEDDING_DIM: int = _settings.EMBEDDING_DIM

RETRIEVAL_INITIAL_K: int = _settings.RETRIEVAL_INITIAL_K
RETRIEVAL_MMR_K: int = _settings.RETRIEVAL_MMR_K
RERANK_TOP_K: int = _settings.RERANK_TOP_K
USER_SUMMARY_K: int = _settings.USER_SUMMARY_K

CHECKPOINT_PATH: Path = _settings.CHECKPOINT_PATH

# ── Per-user daily rate limits ───────────────────────────────────────────
QUICK_DAILY_LIMIT: int = _settings.QUICK_DAILY_LIMIT
DEEP_DAILY_LIMIT: int = _settings.DEEP_DAILY_LIMIT
RATE_LIMIT_DB_PATH: Path = _settings.RATE_LIMIT_DB_PATH

# ── App Settings ────────────────────────────────────────────────────────
APP_TITLE: str = _settings.APP_TITLE
APP_DESCRIPTION: str = _settings.APP_DESCRIPTION
