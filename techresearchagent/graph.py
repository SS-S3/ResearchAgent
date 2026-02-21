"""LangGraph orchestration for TechResearchAgent.

This graph wires routing, retrieval, reflection, and synthesis for quick/deep research modes.
The design emphasizes:
- Explicit state via AgentState TypedDict
- Mode-aware routing (quick vs deep)
- Memory injection from Qdrant summaries
- Retrieval + rerank (MMR, summary-first)
- Reliability via retries and guarded fallbacks
- Structured outputs using Pydantic parsers
- Dual-provider LLM routing (Groq for quick, Fireworks for deep)
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

from jinja2 import Environment, FileSystemLoader, select_autoescape

# Compatibility imports – tests insert both the project root and the
# ``techresearchagent`` package directory onto ``sys.path``.  The codebase
# itself prefers explicit package imports, but we also support the shortened
# names so that ``patch('tools.memory.fetch_past_summaries', ...)`` actually
# affects the object used by ``graph.py``.

# Core LLM helpers
try:
    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover - should only happen in unusual envs
    # fall back to the same imports; let ImportError surface if missing
    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

# local utilities (allow both ``tools`` and ``techresearchagent.tools``)
try:
    from tools import memory, retrieval
except ImportError:
    from techresearchagent.tools import memory, retrieval

# configuration constants
try:
    from config import (
        CHECKPOINT_PATH,
        DEEP_API_KEY,
        DEEP_BASE_URL,
        DEEP_MODEL,
        LLM_REQUEST_TIMEOUT,
        LLM_TEMPERATURE,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        QUICK_API_KEY,
        QUICK_BASE_URL,
        QUICK_MODEL,
        RERANK_TOP_K,
        RETRIEVAL_INITIAL_K,
        RETRIEVAL_MMR_K,
        USER_SUMMARY_K,
    )
except ImportError:  # running as package
    from techresearchagent.config import (
        CHECKPOINT_PATH,
        DEEP_API_KEY,
        DEEP_BASE_URL,
        DEEP_MODEL,
        LLM_REQUEST_TIMEOUT,
        LLM_TEMPERATURE,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
        QUICK_API_KEY,
        QUICK_BASE_URL,
        QUICK_MODEL,
        RERANK_TOP_K,
        RETRIEVAL_INITIAL_K,
        RETRIEVAL_MMR_K,
        USER_SUMMARY_K,
    )

# models are imported similarly so that isinstance checks are consistent
try:
    from models import AgentState, ResearchReport
except ImportError:
    from techresearchagent.models import AgentState, ResearchReport

import aiosqlite

# aiosqlite 0.20+ removed Connection.is_alive(); patch it back so that
# langgraph-checkpoint-sqlite (which calls conn.is_alive() in setup()) works.
if not hasattr(aiosqlite.Connection, "is_alive"):
    aiosqlite.Connection.is_alive = lambda self: self._connection is not None  # type: ignore[attr-defined]

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.constants import END
from langgraph.graph import StateGraph
from tenacity import retry, stop_after_attempt, wait_exponential

from techresearchagent.tools.visualize import detect_numeric_comparison, generate_chart

ROOT_DIR = Path(__file__).resolve().parent
PROMPT_DIR = ROOT_DIR / "prompts"

env = Environment(
    loader=FileSystemLoader(str(PROMPT_DIR)),
    autoescape=select_autoescape(disabled_extensions=(".j2",)),
    trim_blocks=True,
    lstrip_blocks=True,
)


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _quick_llm() -> ChatOpenAI:
    """Factory for quick-mode LLM (Groq / free tier)."""
    api_key = QUICK_API_KEY or OPENAI_API_KEY
    base_url = QUICK_BASE_URL if QUICK_API_KEY else OPENAI_BASE_URL
    return ChatOpenAI(
        api_key=api_key,
        model=QUICK_MODEL,
        base_url=base_url,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_REQUEST_TIMEOUT,
    )


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _deep_llm() -> ChatOpenAI:
    """Factory for deep-mode LLM (Fireworks / OpenRouter)."""
    api_key = DEEP_API_KEY or OPENAI_API_KEY
    base_url = DEEP_BASE_URL if DEEP_API_KEY else OPENAI_BASE_URL
    return ChatOpenAI(
        api_key=api_key,
        model=DEEP_MODEL,
        base_url=base_url,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_REQUEST_TIMEOUT,
    )


def _load_template(name: str) -> ChatPromptTemplate:
    template = env.get_template(name)
    return ChatPromptTemplate.from_template(template.render())


def _accumulate_usage(state: AgentState, usage: Dict[str, int]) -> AgentState:
    merged = state.get("token_usage", {}).copy()
    for key, val in usage.items():
        merged[key] = merged.get(key, 0) + val
    state["token_usage"] = merged
    return state


def _extract_usage(response) -> Dict[str, int]:
    """Extract token usage from an LLM response object.

    Works with ChatOpenAI responses which store usage in response_metadata.
    """
    usage: Dict[str, int] = {}
    if hasattr(response, "response_metadata"):
        meta = response.response_metadata or {}
        token_usage = meta.get("token_usage", {})
        if token_usage:
            usage["prompt_tokens"] = token_usage.get("prompt_tokens", 0)
            usage["completion_tokens"] = token_usage.get("completion_tokens", 0)
            usage["total_tokens"] = token_usage.get("total_tokens", 0)
    return usage


def _get_user_query(messages) -> str:
    """Extract the last human/user query from a list of messages.

    Handles both LangChain BaseMessage objects (produced by the add_messages
    reducer at runtime) and plain dicts (used in tests / raw initial state).
    LangChain uses msg.type == "human" — NOT "user" — for HumanMessage objects.
    """
    for msg in reversed(messages):
        if isinstance(msg, dict):
            if msg.get("role") in ("user", "human"):
                return msg.get("content") or ""
        else:  # BaseMessage subclass guaranteed by add_messages
            if msg.type == "human":
                content = msg.content
                return content if isinstance(content, str) else ""
    return ""


def router_node(state: AgentState) -> AgentState:
    """Decide quick vs deep. Uses explicit mode if provided; otherwise heuristic.

    Heuristic: if user asks for "benchmark", "compare", "architecture", or mentions "deep",
    route to deep; else quick.
    """

    mode = state.get("mode")
    last_user = _get_user_query(state.get("messages", []))
    if not mode:
        lowered = last_user.lower()
        if any(k in lowered for k in ["benchmark", "compare", "architecture", "deep", "tradeoff", "design"]):
            mode = "deep"
        else:
            mode = "quick"
    state["mode"] = mode  # ensure set
    return state


async def inject_memory_node(state: AgentState) -> AgentState:
    """Fetch 3-6 past summaries/preferences from Qdrant and inject into context."""

    user_id = state.get("user_id", "default")
    query = _get_user_query(state.get("messages", []))
    past = await memory.fetch_past_summaries(user_id=user_id, query=query, k=USER_SUMMARY_K)
    # Represent past summaries as Documents for downstream context
    past_docs = [Document(page_content=p["summary"], metadata={"type": "memory", "ts": p.get("ts")}) for p in past]
    existing = state.get("retrieved_context", []) or []
    state["retrieved_context"] = past_docs + existing
    return state


async def quick_research_node(state: AgentState) -> AgentState:
    """Fast path: MMR top-5, Qwen3 generation, structured report with sources."""

    user_id = state.get("user_id", "default")
    query = _get_user_query(state.get("messages", []))

    retriever = await retrieval.get_retriever(user_id=user_id)
    docs = await retriever(query, RETRIEVAL_MMR_K)
    state["retrieved_context"] = docs

    parser = PydanticOutputParser(pydantic_object=ResearchReport)
    prompt = _load_template("system_quick.j2")
    llm = _quick_llm()
    # Use llm directly to capture response_metadata for token tracking
    chain_prompt = prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "query": query,
            "context": [d.page_content for d in docs],
            "past_summaries": [d.page_content for d in state.get("retrieved_context", []) if d.metadata.get("type") == "memory"],
            "format_instructions": parser.get_format_instructions(),
        }
    )
    result = parser.parse(llm_response.content)

    # Enforce exactly 5 sources for quick mode (truncate/pad from retrieved docs)
    sources = [d.metadata.get("source") or d.metadata.get("url") or f"doc-{i}" for i, d in enumerate(docs[:5], 1)]
    result.sources = sources[:5]
    state["report"] = result

    # Track token usage from response metadata
    usage = _extract_usage(llm_response)
    state = _accumulate_usage(state, usage)
    return state


async def deep_research_node(state: AgentState) -> AgentState:
    """Deep path: bulk retrieve, LLM rerank to top-35, initial synthesis."""

    user_id = state.get("user_id", "default")
    query = _get_user_query(state.get("messages", []))

    retriever = await retrieval.get_retriever(user_id=user_id)
    bulk_docs = await retriever(query, RETRIEVAL_INITIAL_K)
    llm = _deep_llm()
    reranked = await retrieval.rerank_with_llm(
        query=query,
        docs=bulk_docs,
        llm=llm,
        top_k=RERANK_TOP_K,
    )
    final_docs = retrieval.mmr_select(reranked, query=query, k=RERANK_TOP_K, lambda_mult=0.5)
    state["retrieved_context"] = final_docs

    parser = PydanticOutputParser(pydantic_object=ResearchReport)
    prompt = _load_template("system_deep.j2")
    chain_prompt = prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "query": query,
            "context": [d.page_content for d in final_docs],
            "past_summaries": [d.page_content for d in state.get("retrieved_context", []) if d.metadata.get("type") == "memory"],
            "format_instructions": parser.get_format_instructions(),
        }
    )
    result = parser.parse(llm_response.content)
    state["report"] = result

    usage = _extract_usage(llm_response)
    state = _accumulate_usage(state, usage)
    return state


async def reflect_node(state: AgentState) -> AgentState:
    """Light reflection to adjust tone/completeness; deep-mode only."""

    if state.get("mode") != "deep" or not state.get("report"):
        return state

    report = state["report"]
    reflection_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a critical reviewer. Tighten clarity, ensure tradeoffs and recommendations are concrete."
                " Return the improved report in JSON.",
            ),
            ("human", "Current report: {report}\n\nFormat: {format_instructions}"),
        ]
    )
    parser = PydanticOutputParser(pydantic_object=ResearchReport)
    llm = _deep_llm()
    chain_prompt = reflection_prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "report": report.model_dump_json(),
            "format_instructions": parser.get_format_instructions(),
        }
    )
    improved = parser.parse(llm_response.content)
    state["report"] = improved

    usage = _extract_usage(llm_response)
    state = _accumulate_usage(state, usage)
    return state


async def synthesize_node(state: AgentState) -> AgentState:
    """Final assembly; ensures sources are attached for quick mode and cost estimates present.

    For deep mode, auto-generates matplotlib charts when ≥3 numeric comparisons are detected.
    """

    report = state.get("report")
    if not report:
        # fallback minimal report
        last_user = _get_user_query(state.get("messages", []))
        report = ResearchReport(query=last_user, findings=["No report generated."], sources=[])

    # Ensure cost estimate exists
    if report.cost_estimate_usd == 0.0:
        prompt_tokens = state.get("token_usage", {}).get("prompt_tokens", 0)
        completion_tokens = state.get("token_usage", {}).get("completion_tokens", 0)
        est_cost = (prompt_tokens + completion_tokens) * 0.000001  # rough placeholder
        report.cost_estimate_usd = round(est_cost, 4)
        report.token_usage = state.get("token_usage", {})

    # Guarantee sources list in quick mode
    if state.get("mode") == "quick" and len(report.sources) < 5:
        docs = state.get("retrieved_context", [])
        fillers = [d.metadata.get("source") or d.metadata.get("url") or f"doc-{i}" for i, d in enumerate(docs, 1)]
        needed = max(0, 5 - len(report.sources))
        report.sources.extend(fillers[:needed])
        report.sources = report.sources[:5]

    # Auto-generate charts for deep mode when numeric comparisons detected
    if state.get("mode") == "deep":
        findings_text = "\n".join(report.findings)
        if detect_numeric_comparison(findings_text):
            try:
                chart_uri = await generate_chart(
                    data_description=findings_text,
                    llm=_deep_llm(),
                    timeout_seconds=30,
                )
                if chart_uri:
                    report.visuals.append(chart_uri)
            except Exception:
                pass  # chart generation is best-effort; never block synthesis

    state["report"] = report
    return state


async def memory_upsert_node(state: AgentState) -> AgentState:
    """Persist deep-mode session summary into Qdrant for future recall."""

    if state.get("mode") != "deep" or not state.get("report"):
        return state
    report = state["report"]
    summary_text = "\n".join(report.findings[:5]) or json.dumps(report.model_dump())
    await memory.upsert_session_summary(
        user_id=state.get("user_id", "default"),
        query=report.query,
        summary=summary_text,
        metadata={"tradeoffs": report.tradeoffs, "recommendations": report.recommendations},
    )
    return state


def _build_workflow() -> StateGraph:
    """Construct and wire the StateGraph (no checkpointer attached yet)."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("inject_memory", inject_memory_node)
    graph.add_node("quick_research", quick_research_node)
    graph.add_node("deep_research", deep_research_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("memory_upsert", memory_upsert_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        lambda state: state.get("mode", "quick"),
        {
            "quick": "quick_research",
            "deep": "inject_memory",
        },
    )

    graph.add_edge("inject_memory", "deep_research")
    graph.add_edge("quick_research", "synthesize")
    graph.add_edge("deep_research", "reflect")
    graph.add_edge("reflect", "synthesize")

    graph.add_conditional_edges(
        "synthesize",
        lambda state: "memory" if state.get("mode") == "deep" else "end",
        {
            "memory": "memory_upsert",
            "end": END,
        },
    )
    graph.add_edge("memory_upsert", END)
    return graph


def build_graph() -> Any:
    """Return a compiled graph backed by MemorySaver.

    MemorySaver supports both sync and async checkpoint methods, so the graph
    can be safely called with either ``invoke`` or ``ainvoke`` without hitting
    the 'SqliteSaver does not support async methods' error.

    For production use with persistent SQLite storage, use
    ``async_graph_context()`` instead.
    """
    checkpointer = MemorySaver()
    return _build_workflow().compile(checkpointer=checkpointer)


@asynccontextmanager
async def async_graph_context() -> AsyncIterator[Any]:
    """Async context manager that yields a graph with AsyncSqliteSaver.

    This variant persists conversation checkpoints to SQLite and is safe to
    use with ``graph.ainvoke()`` because AsyncSqliteSaver implements the full
    async checkpoint interface required by LangGraph.

    Usage::

        async with async_graph_context() as graph:
            result = await graph.ainvoke(state, config=config)
    """
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(str(CHECKPOINT_PATH)) as db:
        checkpointer = AsyncSqliteSaver(db)
        yield _build_workflow().compile(checkpointer=checkpointer)


if __name__ == "__main__":
    app = build_graph()
    print(app)
