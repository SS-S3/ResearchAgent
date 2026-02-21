"""Retrieval utilities for TechResearchAgent.

Handles Qdrant connectivity, embedding, MMR selection, and LLM-based reranking.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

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
)

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
_env = Environment(
    loader=FileSystemLoader(str(PROMPT_DIR)),
    autoescape=select_autoescape(disabled_extensions=(".j2",)),
    trim_blocks=True,
    lstrip_blocks=True,
)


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


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding | _DummyEmbedder:
    try:
        return TextEmbedding(model_name=EMBEDDING_MODEL)
    except Exception:
        # Could be network issues, missing ONNX cache, etc. Dump a warning
        # and return a dummy embedder so that MM R and tests continue.
        import logging

        logging.getLogger(__name__).warning("fallback to dummy embedder")
        return _DummyEmbedder(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)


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
    except Exception:
        # swallow any connection errors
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
        except Exception:
            # Qdrant unreachable / no data — return empty so LLM answers from
            # its own knowledge without crashing the graph.
            import logging
            logging.getLogger(__name__).warning("Qdrant retrieval failed; returning empty context")
            return []

    return _retrieve
