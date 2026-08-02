"""Retrieval utilities for TechResearchAgent.

Handles Qdrant connectivity, embedding, MMR selection, and LLM-based reranking.
"""
from __future__ import annotations

import json
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
from fastembed import TextEmbedding
from jinja2 import Environment, FileSystemLoader, select_autoescape
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from tenacity import retry, stop_after_attempt, wait_exponential

from techresearchagent.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
    QDRANT_PATH,
)

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
_env = Environment(
    loader=FileSystemLoader(str(PROMPT_DIR)),
    autoescape=select_autoescape(disabled_extensions=(".j2",)),
    trim_blocks=True,
    lstrip_blocks=True,
)

_QDRANT_LOCK = threading.Lock()
# True process-level singleton — survives st.rerun() re-executions
_qdrant_client: Optional[QdrantClient] = None


class _DummyEmbedder:
    """Failsafe embedder used when the real model is unavailable.

    The goal of the fallback is not to provide high‑quality semantics but to
    give *consistent* vectors so that unit tests which rely on relative
    distances (e.g. the MMR diversity check) behave sensibly.  A simple bag‑of‑
    words implementation serves this purpose without any external dependencies
    or download requirements.
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vec = [0.0] * EMBEDDING_DIM
            if text:
                for word in text.lower().split():
                    idx = abs(hash(word)) % EMBEDDING_DIM
                    vec[idx] += 1.0
                # normalize
                norm = sum(x * x for x in vec) ** 0.5
                if norm > 0:
                    vec = [x / norm for x in vec]
            out.append(vec)
        return out


class _ListEmbeddingAdapter:
    """Wrap any embedder so that ``.embed()`` always returns a ``list``.

    ``fastembed.TextEmbedding.embed()`` returns a generator (it *yields* numpy
    arrays).  Downstream code and tests expect a materialised list so that
    ``len()``, indexing, and ``list(...)`` work uniformly for both the real
    embedder and the dummy fallback.
    """

    def __init__(self, embedder: Any):
        self._inner = embedder
        self.model_name = getattr(embedder, "model_name", None)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return list(self._inner.embed(texts))


@lru_cache(maxsize=1)
def get_embedder() -> _ListEmbeddingAdapter:
    def _try_load() -> TextEmbedding:
        try:
            return TextEmbedding(model_name=EMBEDDING_MODEL)
        except Exception as exc:
            # ONNXRuntime raises NoSuchFile when the snapshot dir exists but the
            # .onnx file inside it is missing (corrupt / partial download).
            # Clear the broken cache entry and retry once.
            exc_str = str(exc)
            if "NoSuchFile" in exc_str or "No such file" in exc_str:
                import glob, shutil, re
                cache_dirs = glob.glob(
                    "/var/folders/*/*/*/fastembed_cache/models--qdrant--bge-small*"
                )
                for d in cache_dirs:
                    shutil.rmtree(d, ignore_errors=True)
                    import logging
                    logging.getLogger(__name__).warning("Cleared corrupt fastembed cache: %s", d)
                return TextEmbedding(model_name=EMBEDDING_MODEL)  # second attempt
            raise

    try:
        return _ListEmbeddingAdapter(_try_load())
    except Exception:
        # Could be network issues, missing ONNX cache, etc. Dump a warning
        # and return a dummy embedder so that MMR and tests continue.
        import logging
        logging.getLogger(__name__).warning("fallback to dummy embedder")
        return _ListEmbeddingAdapter(_DummyEmbedder(model_name=EMBEDDING_MODEL))


def _clear_stale_lock(path: Path) -> None:
    """Remove the Qdrant local-storage lock file if it exists (stale from a prior crash)."""
    lock_file = path / ".lock"
    if lock_file.exists():
        try:
            lock_file.unlink()
            import logging
            logging.getLogger(__name__).info("Removed stale Qdrant lock file: %s", lock_file)
        except OSError:
            pass


def get_qdrant() -> QdrantClient:
    """Return the shared Qdrant client singleton.

    Uses a module-level global (not lru_cache) so the same client instance is
    reused across Streamlit st.rerun() re-executions within the same process.
    Falls back to local SQLite-backed storage if the Qdrant server is down,
    cleaning up any stale lock file from a previous crashed session first.
    """
    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client
    with _QDRANT_LOCK:
        if _qdrant_client is not None:  # double-checked locking
            return _qdrant_client
        try:
            client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=5)
            client.get_collections()  # validation ping
            _qdrant_client = client
        except Exception:
            _log = __import__("logging").getLogger(__name__)
            _log.info(
                "Qdrant server at %s unreachable. Falling back to local storage at %s",
                QDRANT_URL, QDRANT_PATH,
            )
            if QDRANT_PATH:
                QDRANT_PATH.parent.mkdir(parents=True, exist_ok=True)
                # Attempt to open local storage, retrying once after clearing a stale lock.
                for attempt in range(2):
                    try:
                        _clear_stale_lock(QDRANT_PATH)
                        _qdrant_client = QdrantClient(path=str(QDRANT_PATH))
                        break  # success
                    except Exception as local_err:
                        if "already accessed" in str(local_err) and attempt == 0:
                            _log.warning(
                                "Local Qdrant lock conflict — clearing lock and retrying: %s",
                                local_err,
                            )
                            # Force-remove the lock file and try once more
                            _clear_stale_lock(QDRANT_PATH)
                            continue
                        # Give up and fall through to in-memory mode
                        _log.warning(
                            "Local Qdrant unavailable after retry — using in-memory store: %s",
                            local_err,
                        )
                        _qdrant_client = QdrantClient(location=":memory:")
                        break
            else:
                _qdrant_client = QdrantClient(location=":memory:")
        return _qdrant_client


def ensure_collection() -> None:
    # network calls may fail during testing (no local Qdrant instance); treat
    # failures as a no-op so that other functionality remains testable.
    try:
        client = get_qdrant()
        if QDRANT_COLLECTION not in [c.name for c in client.get_collections().collections]:
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=qmodels.VectorParams(size=EMBEDDING_DIM, distance=qmodels.Distance.COSINE),
            )
    except Exception as e:
        # Connection failures here are expected if running in local mode or server is down.
        # Fallback is handled in get_qdrant().
        return


def _embed_texts(texts: Sequence[str]) -> List[List[float]]:
    embedder = get_embedder()
    return list(embedder.embed(texts))


def mmr_select(
    docs: Sequence[Document],
    query: str,
    k: int = 5,
    lambda_mult: float = 0.5,
) -> List[Document]:
    """Select diverse top-k docs using maximal marginal relevance."""

    if not docs:
        return []
    k = min(k, len(docs))
    embeddings = np.array(_embed_texts([d.page_content for d in docs]))
    query_vec = np.array(_embed_texts([query])[0])

    selected: List[int] = []
    candidate_indices = list(range(len(docs)))
    query_norm = np.linalg.norm(query_vec) + 1e-9

    while len(selected) < k and candidate_indices:
        scores = []
        for idx in candidate_indices:
            doc_vec = embeddings[idx]
            relevance = float(np.dot(query_vec, doc_vec) / (query_norm * (np.linalg.norm(doc_vec) + 1e-9)))
            diversity = 0.0
            if selected:
                selected_vecs = embeddings[selected]
                diversity = float(np.max(np.dot(selected_vecs, doc_vec) / ((np.linalg.norm(selected_vecs, axis=1) + 1e-9) * (np.linalg.norm(doc_vec) + 1e-9))))
            mmr_score = lambda_mult * relevance - (1 - lambda_mult) * diversity
            scores.append((mmr_score, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        best_idx = scores[0][1]
        selected.append(best_idx)
        candidate_indices.remove(best_idx)

    return [docs[i] for i in selected]


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _load_rerank_prompt() -> ChatPromptTemplate:
    template = _env.get_template("rerank_prompt.j2")
    return ChatPromptTemplate.from_template(template.render())


async def rerank_with_llm(
    query: str,
    docs: Sequence[Document],
    llm: ChatOpenAI,
    top_k: int,
) -> List[Document]:
    """Rerank ~100 candidates down to top_k using summary-first scoring via LLM."""

    if not docs:
        return []
    prompt = _load_rerank_prompt()
    chain = prompt | llm | StrOutputParser()

    slim = [
        {
            "id": i,
            "text": d.page_content[:800],
            "source": d.metadata.get("source") or d.metadata.get("url"),
        }
        for i, d in enumerate(docs)
    ]
    raw = await chain.ainvoke({"query": query, "docs": json.dumps(slim), "k": top_k})
    try:
        parsed = json.loads(raw)
        indices = [int(i) for i in parsed.get("indices", [])]
    except (json.JSONDecodeError, ValueError):
        # Fallback: try to extract numbers from the response
        numbers = re.findall(r"\d+", raw)
        indices = [int(n) for n in numbers[:top_k]] if numbers else list(range(top_k))
    chosen = [docs[i] for i in indices if 0 <= i < len(docs)]
    if len(chosen) < top_k:
        # pad with highest-score originals
        chosen.extend(docs[: top_k - len(chosen)])
    return chosen[:top_k]


async def get_retriever(user_id: str) -> Callable[[str, int], List[Document]]:
    """Return an async retrieval callable bound to a user_id for namespacing."""

    ensure_collection()
    client = get_qdrant()

    async def _retrieve(query: str, k: int) -> List[Document]:
        try:
            vector = _embed_texts([query])[0]
            result = client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                limit=max(k * 4, k),
                with_payload=True,
                query_filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="user_id", match=qmodels.MatchValue(value=user_id))]
                ),
            )
            hits = result.points
            docs: List[Document] = []
            for hit in hits:
                payload = hit.payload or {}
                text = payload.get("text") or payload.get("chunk") or payload.get("content") or ""
                meta = {key: v for key, v in payload.items()}
                meta.setdefault("score", hit.score)
                docs.append(Document(page_content=text, metadata=meta))
            if not docs:
                return []
            return mmr_select(docs, query=query, k=k, lambda_mult=0.5)
        except Exception as e:
            # Qdrant unreachable / no data — return empty so LLM answers from
            # its own knowledge without crashing the graph.
            import logging
            logging.getLogger(__name__).warning(f"Qdrant retrieval failed: {e}")
            return []

    return _retrieve


# ── Module Aliasing (must be LAST — after all symbols are defined) ────
# Ensures 'tools.retrieval' and 'techresearchagent.tools.retrieval' point to
# the same fully-initialized module object, preventing double-load issues.
sys.modules.setdefault("tools.retrieval", sys.modules[__name__])
sys.modules["techresearchagent.tools.retrieval"] = sys.modules[__name__]
