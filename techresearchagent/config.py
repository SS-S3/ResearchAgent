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

    # ── Quick-mode LLM (Groq / OpenRouter free tier) ──────────────────
    QUICK_API_KEY: str = Field("", description="API key for quick-mode provider (Groq).")
    QUICK_BASE_URL: str = Field(
        "https://api.groq.com/openai/v1",
        description="OpenAI-compatible base URL for quick mode.",
    )
    QUICK_MODEL: str = Field(
        "llama-3.3-70b-versatile",
        description="Model name for quick-mode inference.",
    )

    # ── Deep-mode LLM (Fireworks / OpenRouter) ────────────────────────
    DEEP_API_KEY: str = Field("", description="API key for deep-mode provider.")
    DEEP_BASE_URL: str = Field(
        "https://api.fireworks.ai/inference/v1",
        description="OpenAI-compatible base URL for deep mode.",
    )
    DEEP_MODEL: str = Field(
        "accounts/fireworks/models/glm-4-9b-chat",
        description="Model name for deep-mode inference.",
    )

    # ── Legacy single-endpoint fallback (used if QUICK/DEEP keys empty) ─
    OPENAI_API_KEY: str = Field("", description="Fallback OpenAI-compatible API key.")
    OPENAI_BASE_URL: str = Field(
        "https://api.openai.com/v1",
        description="Fallback base URL.",
    )

    # ── LLM behaviour ─────────────────────────────────────────────────
    LLM_TEMPERATURE: float = Field(0.2, ge=0.0, le=2.0)
    LLM_REQUEST_TIMEOUT: int = Field(180, description="Per-request timeout in seconds (deep mode can use up to ~2 min).")
    DEEP_MAX_TOKENS: int = Field(8192, description="Max output tokens for deep-mode LLM calls.")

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

DEEP_API_KEY: str = _settings.DEEP_API_KEY
DEEP_BASE_URL: str = _settings.DEEP_BASE_URL
DEEP_MODEL: str = _settings.DEEP_MODEL

OPENAI_API_KEY: str = _settings.OPENAI_API_KEY
OPENAI_BASE_URL: str = _settings.OPENAI_BASE_URL

LLM_TEMPERATURE: float = _settings.LLM_TEMPERATURE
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

# ── App Settings ────────────────────────────────────────────────────────
APP_TITLE: str = _settings.APP_TITLE
APP_DESCRIPTION: str = _settings.APP_DESCRIPTION
