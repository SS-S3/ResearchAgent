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
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Environment, FileSystemLoader, select_autoescape
from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.constants import END
from langgraph.graph import StateGraph
from tenacity import retry, stop_after_attempt, wait_exponential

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
from models import AgentState, ResearchReport
from tools import memory, retrieval
from tools.visualize import detect_numeric_comparison, generate_chart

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


def router_node(state: AgentState) -> AgentState:
    """Decide quick vs deep. Uses explicit mode if provided; otherwise heuristic.

    Heuristic: if user asks for "benchmark", "compare", "architecture", or mentions "deep",
    route to deep; else quick.
    """

    mode = state.get("mode")
    last_user = ""
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            last_user = msg.get("content", "")
            break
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
    query = None
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            query = msg.get("content", "")
            break
    past = await memory.fetch_past_summaries(user_id=user_id, query=query or "", k=USER_SUMMARY_K)
    # Represent past summaries as Documents for downstream context
    past_docs = [Document(page_content=p["summary"], metadata={"type": "memory", "ts": p.get("ts")}) for p in past]
    existing = state.get("retrieved_context", []) or []
    state["retrieved_context"] = past_docs + existing
    return state


async def quick_research_node(state: AgentState) -> AgentState:
    """Fast path: MMR top-5, Qwen3 generation, structured report with sources."""

    user_id = state.get("user_id", "default")
    query = ""
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            query = msg.get("content", "")
            break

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
    query = ""
    for msg in reversed(state.get("messages", [])):
        if msg.get("role") == "user":
            query = msg.get("content", "")
            break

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
        last_user = next((m.get("content") for m in reversed(state.get("messages", [])) if m.get("role") == "user"), "")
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


def build_graph() -> Any:
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("inject_memory", inject_memory_node)
    graph.add_node("quick_research", quick_research_node)
    graph.add_node("deep_research", deep_research_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("memory_upsert", memory_upsert_node)

    graph.set_entry_point("router")

    # Route based on mode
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

    # Only deep mode persists memory
    graph.add_conditional_edges(
        "synthesize",
        lambda state: "memory" if state.get("mode") == "deep" else "end",
        {
            "memory": "memory_upsert",
            "end": END,
        },
    )
    graph.add_edge("memory_upsert", END)

    # Ensure checkpoint directory exists
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn=conn)
    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    app = build_graph()
    print(app)
