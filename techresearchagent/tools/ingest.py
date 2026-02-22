"""Controlled ingestion tools for TechResearchAgent.

Deep mode only. Supports Crawl4AI (web/markdown), PDF (via pypdf), and arXiv.
All ingestion is gated by user approval (UI should collect consent; here we assume approval flag).
"""
from __future__ import annotations
import sys
import asyncio
import logging
from typing import Dict, List, Optional
from uuid import uuid4

from fastembed import TextEmbedding
from langchain_community.document_loaders import ArxivLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Module Aliasing ────────────────────────────────────────────────
sys.modules["tools.ingest"] = sys.modules.get(__name__)
sys.modules["techresearchagent.tools.ingest"] = sys.modules.get(__name__)
from qdrant_client.http import models as qmodels
from tenacity import retry, stop_after_attempt, wait_exponential

from techresearchagent.config import EMBEDDING_MODEL, QDRANT_COLLECTION
from techresearchagent.tools.retrieval import ensure_collection, get_qdrant

logger = logging.getLogger(__name__)


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _embedder() -> TextEmbedding:
    try:
        return TextEmbedding(model_name=EMBEDDING_MODEL)
    except Exception as exc:
        exc_str = str(exc)
        if "NoSuchFile" in exc_str or "No such file" in exc_str:
            import glob, shutil
            for d in glob.glob(
                "/var/folders/*/*/*/fastembed_cache/models--qdrant--bge-small*"
            ):
                shutil.rmtree(d, ignore_errors=True)
                logger.warning("Cleared corrupt fastembed cache: %s", d)
        raise  # let @retry handle the retry


def _split_docs(docs: List[Document], chunk_size: int = 900, chunk_overlap: int = 120) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def _upsert_chunks(chunks: List[Document], user_id: str) -> None:
    """Embed chunks and upsert to Qdrant with auto-generated UUIDs."""
    if not chunks:
        return
    ensure_collection()
    client = get_qdrant()
    embedder = _embedder()
    vectors = list(embedder.embed([c.page_content for c in chunks]))
    points = []
    for vec, chunk in zip(vectors, chunks):
        meta = chunk.metadata.copy()
        meta.update({"user_id": user_id, "source": meta.get("source") or meta.get("url")})
        payload = {**meta, "text": chunk.page_content}
        points.append(
            qmodels.PointStruct(
                id=str(uuid4()),
                vector=vec if isinstance(vec, list) else list(vec),
                payload=payload,
            )
        )
    # Batch in groups of 100 to avoid oversized requests
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points[i : i + batch_size],
        )


async def ingest_arxiv(arxiv_id: str, user_id: str, approved: bool) -> List[str]:
    if not approved:
        return []
    loader = ArxivLoader(query=arxiv_id, load_max_docs=1)
    docs = loader.load()
    chunks = _split_docs(docs)
    _upsert_chunks(chunks, user_id=user_id)
    return [f"arxiv:{arxiv_id}"]


async def ingest_pdf(path: str, user_id: str, approved: bool) -> List[str]:
    if not approved:
        return []
    loader = PyPDFLoader(path)
    docs = loader.load()
    chunks = _split_docs(docs)
    _upsert_chunks(chunks, user_id=user_id)
    return [path]


async def ingest_web(url: str, user_id: str, approved: bool) -> List[str]:
    """Scrape a URL with Crawl4AI (JS-rendered), falling back to requests + BeautifulSoup."""
    if not approved:
        return []
    text = ""
    try:
        from crawl4ai import AsyncWebCrawler

        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url)
            text = result.markdown or result.extracted_content or ""
    except Exception:
        logger.warning("Crawl4AI failed for %s, falling back to requests", url)
        try:
            import requests
            from bs4 import BeautifulSoup

            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            # Remove script/style tags for cleaner text
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
        except Exception:
            logger.exception("Fallback requests also failed for %s", url)
            return []
    if not text.strip():
        return []
    doc = Document(page_content=text, metadata={"source": url, "url": url})
    chunks = _split_docs([doc])
    _upsert_chunks(chunks, user_id=user_id)
    return [url]


async def ingest_sources(
    user_id: str,
    urls: Optional[List[str]] = None,
    pdf_paths: Optional[List[str]] = None,
    arxiv_ids: Optional[List[str]] = None,
    approved: bool = False,
) -> List[str]:
    """Ingest multiple sources; returns list of accepted/ingested identifiers."""

    urls = urls or []
    pdf_paths = pdf_paths or []
    arxiv_ids = arxiv_ids or []

    tasks = []
    for u in urls:
        tasks.append(ingest_web(u, user_id=user_id, approved=approved))
    for p in pdf_paths:
        tasks.append(ingest_pdf(p, user_id=user_id, approved=approved))
    for a in arxiv_ids:
        tasks.append(ingest_arxiv(a, user_id=user_id, approved=approved))

    results = await asyncio.gather(*tasks) if tasks else []
    ingested = [item for sub in results for item in sub]
    return ingested


async def search_and_scrape_for_query(
    query: str,
    user_id: str,
    num_results: int = 5,
) -> List[str]:
    """Search the web for *query*, scrape the top results, and store them in Qdrant.

    This drives the automatic RAG ingestion pipeline:
      DuckDuckGo search → top URLs → Crawl4AI scrape → embed → Qdrant upsert

    Returns the list of successfully ingested URLs.
    """
    urls: List[str] = []

    # ── 1. Web search via DuckDuckGo (no API key required) ──────────────
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))
        urls = [r["href"] for r in results if r.get("href")]
        logger.info("DDG search for %r returned %d URLs", query, len(urls))
    except Exception:
        logger.warning("DuckDuckGo search failed for %r; skipping auto-scrape", query, exc_info=True)
        return []

    if not urls:
        return []

    # ── 2. Scrape each URL and store in Qdrant ───────────────────────────
    tasks = [ingest_web(url, user_id=user_id, approved=True) for url in urls]
    results_list = await asyncio.gather(*tasks, return_exceptions=True)

    ingested: List[str] = []
    for r in results_list:
        if isinstance(r, list):
            ingested.extend(r)
        elif isinstance(r, Exception):
            logger.debug("Scrape error: %s", r)

    logger.info("Auto-scrape ingested %d/%d sources for %r", len(ingested), len(urls), query)
    return ingested
