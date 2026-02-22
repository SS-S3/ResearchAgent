"""Long-term memory utilities backed by Qdrant.

Stores and retrieves session summaries and user preferences to inject into future queries.
"""
from __future__ import annotations
import sys
import time
from typing import Dict, List
from uuid import uuid4

from fastembed import TextEmbedding
from qdrant_client.http import models as qmodels
from tenacity import retry, stop_after_attempt, wait_exponential

# ── Module Aliasing ────────────────────────────────────────────────
sys.modules["tools.memory"] = sys.modules.get(__name__)
sys.modules["techresearchagent.tools.memory"] = sys.modules.get(__name__)

from techresearchagent.config import EMBEDDING_MODEL, QDRANT_COLLECTION
from techresearchagent.tools.retrieval import ensure_collection, get_qdrant


def _client():
    """Return the cached Qdrant client."""
    return get_qdrant()


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBEDDING_MODEL)


def _embed(text: str) -> List[float]:
    return list(_embedder().embed([text]))[0]


def _ensure() -> None:
    ensure_collection()


async def fetch_past_summaries(user_id: str, query: str, k: int) -> List[Dict]:
    """Retrieve k most relevant past summaries for this user."""

    try:
        _ensure()
        client = _client()
        vector = _embed(query)
        result = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            limit=k,
            with_payload=True,
            query_filter=qmodels.Filter(
                must=[qmodels.FieldCondition(key="type", match=qmodels.MatchValue(value="memory")),
                      qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=user_id))]
            ),
        )
        results: List[Dict] = []
        for hit in result.points:
            payload = hit.payload or {}
            results.append(
                {
                    "summary": payload.get("summary", ""),
                    "ts": payload.get("ts"),
                    "query": payload.get("query", ""),
                }
            )
        return results
    except Exception as e:
        # if Qdrant is unreachable just act like there is no memory
        import logging
        logging.getLogger(__name__).warning(f"Qdrant memory fetch failed: {e}")
        return []


async def upsert_session_summary(user_id: str, query: str, summary: str, metadata: Dict) -> None:
    """Persist a session summary as long-term memory."""

    _ensure()
    client = _client()
    payload = {
        "type": "memory",
        "user_id": user_id,
        "query": query,
        "summary": summary,
        "ts": int(time.time()),
    }
    payload.update(metadata or {})
    vector = _embed(summary)
    try:
        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                qmodels.PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload=payload,
                )
            ],
        )
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Qdrant memory upsert failed: {e}")
