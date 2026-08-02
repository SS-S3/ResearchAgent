"""LangGraph orchestration for TechResearchAgent.

This graph wires routing, retrieval, reflection, and synthesis for quick/deep research modes.
The design emphasizes:
- Explicit state via AgentState TypedDict
- Mode-aware routing (quick vs deep)
- Memory injection from Qdrant summaries
- Retrieval + rerank (MMR, summary-first)
- Reliability via retries and guarded fallbacks
- Structured outputs using Pydantic parsers
- Groq-only LLM routing (llama-3.1-8b-instant for quick, openai/gpt-oss-120b for deep)
- Per-user daily rate limiting (15/day quick, 5/day deep)
"""
from __future__ import annotations

import json
import logging
import re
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
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover - should only happen in unusual envs
    # fall back to the same imports; let ImportError surface if missing
    from langchain_core.documents import Document
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

# local utilities (allow both ``tools`` and ``techresearchagent.tools``)
try:
    from tools import memory, retrieval
    from tools.ingest import search_and_scrape_for_query
    from tools.rate_limiter import RateLimitExceededError, check_and_increment
except ImportError:
    from techresearchagent.tools import memory, retrieval
    from techresearchagent.tools.ingest import search_and_scrape_for_query
    from techresearchagent.tools.rate_limiter import RateLimitExceededError, check_and_increment

# configuration constants
try:
    from config import (
        CHECKPOINT_PATH,
        DEEP_API_KEY,
        DEEP_BASE_URL,
        DEEP_MAX_TOKENS,
        DEEP_MODEL,
        LLM_REQUEST_TIMEOUT,
        LLM_TEMPERATURE,
        LLM_TEMPERATURE_DEEP,
        LLM_TEMPERATURE_QUICK,
        QUICK_API_KEY,
        QUICK_BASE_URL,
        QUICK_MAX_TOKENS,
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
        DEEP_MAX_TOKENS,
        DEEP_MODEL,
        LLM_REQUEST_TIMEOUT,
        LLM_TEMPERATURE,
        LLM_TEMPERATURE_DEEP,
        LLM_TEMPERATURE_QUICK,
        QUICK_API_KEY,
        QUICK_BASE_URL,
        QUICK_MAX_TOKENS,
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
    """Factory for quick-mode LLM (Groq — llama-3.1-8b-instant), low temperature, capped tokens."""
    return ChatOpenAI(
        api_key=QUICK_API_KEY,
        model=QUICK_MODEL,
        base_url=QUICK_BASE_URL,
        temperature=LLM_TEMPERATURE_QUICK,
        timeout=LLM_REQUEST_TIMEOUT,
        max_tokens=QUICK_MAX_TOKENS,
    )


@retry(wait=wait_exponential(multiplier=1, min=1, max=6), stop=stop_after_attempt(3))
def _deep_llm() -> ChatOpenAI:
    """Factory for deep-mode LLM (Groq — openai/gpt-oss-120b) with high output token budget.

    Groq-only: uses DEEP_API_KEY if set (any Groq key), otherwise falls back to
    QUICK_API_KEY so a single Groq key powers both modes.
    """
    api_key = DEEP_API_KEY or QUICK_API_KEY
    return ChatOpenAI(
        api_key=api_key,
        model=DEEP_MODEL,
        base_url=DEEP_BASE_URL,
        temperature=LLM_TEMPERATURE_DEEP,
        timeout=LLM_REQUEST_TIMEOUT,
        max_tokens=DEEP_MAX_TOKENS,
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


_log = logging.getLogger(__name__)


def _parse_report(raw: str, query: str) -> ResearchReport:
    """Robustly parse an LLM response into a ResearchReport.

    Handles the common failure modes of reasoning / thinking models (e.g. Qwen):
      1. ``<think>…</think>`` blocks emitted before the JSON.
      2. Markdown code fences  (```json … ```  or  ``` … ```).
      3. Conversational preamble / postamble around the JSON object.
      4. Trailing commas or other minor JSON quirks via a lenient pass.

    Falls back to a minimal report with the raw text as a finding rather than
    raising, so the user always gets usable output.
    """
    # ── Step 1: strip <think>…</think> reasoning blocks ──────────────
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # ── Step 2: strip markdown code fences ───────────────────────────
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        # ── Step 3: find the outermost JSON object brace span ─────────
        start = text.find("{")
        if start != -1:
            # Walk forward tracking brace depth to find matching closing brace
            depth = 0
            end = start
            in_string = False
            escape_next = False
            for i, ch in enumerate(text[start:], start):
                if escape_next:
                    escape_next = False
                    continue
                if ch == "\\" and in_string:
                    escape_next = True
                    continue
                if ch == '"' and not escape_next:
                    in_string = not in_string
                if not in_string:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
            text = text[start : end + 1]

    # ── Step 4: attempt standard parse ───────────────────────────────
    parser = PydanticOutputParser(pydantic_object=ResearchReport)
    try:
        return parser.parse(text)
    except Exception:
        pass

    # ── Step 5: lenient parse — fix trailing commas, then try again ──
    try:
        # Remove trailing commas before } or ] (common LLM JSON mistake)
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        data = json.loads(cleaned)
        data.setdefault("query", query)
        return ResearchReport(**data)
    except Exception:
        pass

    # ── Step 6: try json.loads on the raw text as last resort ─────────
    try:
        data = json.loads(raw)
        data.setdefault("query", query)
        return ResearchReport(**data)
    except Exception:
        pass

    # ── Step 7: return a minimal report so the pipeline never crashes ─
    _log.warning("_parse_report: all parse attempts failed; returning fallback report. Raw prefix: %r", raw[:300])
    return ResearchReport(
        query=query,
        findings=[
            "⚠️ The model response could not be parsed as structured JSON. "
            "Raw output excerpt below:",
            raw[:2000],
        ],
        recommendations=["Try re-running the query. If the issue persists, switch to Quick mode."],
        sources=[],
    )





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


async def rate_limit_node(state: AgentState) -> AgentState:
    """Enforce per-user daily request caps for the active mode.

    Quick mode: QUICK_DAILY_LIMIT (15) requests/user/day.
    Deep  mode: DEEP_DAILY_LIMIT  (5)  requests/user/day.

    Raises ``RateLimitExceededError`` when the quota is exhausted so the caller
    (UI) can surface a friendly message.  Otherwise atomically increments the
    counter and returns the state unchanged.
    """
    user_id = state.get("user_id", "default")
    mode = state.get("mode", "quick")
    usage = await check_and_increment(user_id=user_id, mode=mode)
    _log.info(
        "rate_limit: user=%s mode=%s usage=%s",
        user_id,
        mode,
        usage,
    )
    return state


async def auto_ingest_node(state: AgentState) -> AgentState:
    """Automatically search the web and scrape top results for the user query.

    This node drives the live RAG ingestion pipeline:
      DuckDuckGo search → top URLs → scrape (Crawl4AI / requests) → embed → Qdrant

    Quick mode scrapes 3 URLs; deep mode scrapes 6 for broader coverage.
    The scraped content is immediately available for the downstream retrieval node.
    """
    import logging
    _log = logging.getLogger(__name__)

    user_id = state.get("user_id", "default")
    query = _get_user_query(state.get("messages", []))
    mode = state.get("mode", "quick")
    # Quick: 4 URLs (speed matters); Deep: 12 URLs (breadth for SLR)
    num_results = 4 if mode == "quick" else 12

    if not query:
        return state

    try:
        ingested = await search_and_scrape_for_query(
            query=query,
            user_id=user_id,
            num_results=num_results,
        )
        existing = state.get("ingested_sources", []) or []
        state["ingested_sources"] = existing + ingested
        _log.info("auto_ingest_node: stored %d new sources for user=%s", len(ingested), user_id)
    except Exception:
        _log.warning("auto_ingest_node failed; continuing without fresh scrape", exc_info=True)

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

    _parser = PydanticOutputParser(pydantic_object=ResearchReport)
    prompt = _load_template("system_quick.j2")
    llm = _quick_llm()
    # Use llm directly to capture response_metadata for token tracking
    chain_prompt = prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "query": query,
            "context": [d.page_content for d in docs],
            "past_summaries": [d.page_content for d in state.get("retrieved_context", []) if d.metadata.get("type") == "memory"],
            "format_instructions": _parser.get_format_instructions(),
        }
    )
    result = _parse_report(llm_response.content, query)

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

    _parser = PydanticOutputParser(pydantic_object=ResearchReport)
    prompt = _load_template("system_deep.j2")
    chain_prompt = prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "query": query,
            "context": [d.page_content for d in final_docs],
            "past_summaries": [d.page_content for d in state.get("retrieved_context", []) if d.metadata.get("type") == "memory"],
            "format_instructions": _parser.get_format_instructions(),
        }
    )
    result = _parse_report(llm_response.content, query)
    state["report"] = result

    usage = _extract_usage(llm_response)
    state = _accumulate_usage(state, usage)
    return state


async def reflect_node(state: AgentState) -> AgentState:
    """SLR quality-review pass for deep mode.

    Checks every section of the report for completeness and depth.
    Builds a targeted critique then requests the LLM to expand and improve
    exactly the sections that are thin or missing.
    """
    if state.get("mode") != "deep" or not state.get("report"):
        return state

    report = state["report"]

    # ── 1. Audit which SLR sections need improvement ──────────────────
    issues: list[str] = []

    if len(report.introduction) < 300:
        issues.append("introduction is too short (< 300 chars); expand with historical context and scope")
    if len(report.methodology) < 150:
        issues.append("methodology is missing or too brief; describe the search strategy and inclusion criteria")
    if len(report.state_of_the_art) < 4:
        issues.append(f"state_of_the_art has only {len(report.state_of_the_art)} entries; add more thematic clusters covering all major aspects")
    for i, soa in enumerate(report.state_of_the_art):
        if len(soa) < 150:
            issues.append(f"state_of_the_art[{i}] is too thin; expand with specific systems, metrics, and paper references")
    if len(report.comparative_analysis) < 300:
        issues.append("comparative_analysis lacks depth; add a comparison table and benchmark figures")
    if len(report.tradeoffs) < 5:
        issues.append("tradeoffs list needs at least 8 items covering accuracy/efficiency, open vs proprietary, etc.")
    if len(report.research_gaps) < 4:
        issues.append("research_gaps needs at least 6 concrete open problems with evidence from the literature")
    if len(report.future_directions) < 4:
        issues.append("future_directions needs at least 6 items across near/medium/long-term horizons")
    if len(report.findings) < 3:
        issues.append("findings need at least 5 high-level practitioner take-aways")
    if len(report.recommendations) < 4:
        issues.append("recommendations need at least 6 concrete actionable items")
    if len(report.conclusion) < 200:
        issues.append("conclusion is too brief; synthesise the core answer and open challenges")
    if len(report.sources) < 5:
        issues.append("cite more sources — at least 8 URLs/paper titles from the retrieved context")

    # If quality is already acceptable, return unchanged
    if not issues:
        return state

    critique = "\n".join(f"- {iss}" for iss in issues)

    reflection_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a senior academic editor reviewing a Systematic Literature Review (SLR).
Your task is to fix the specific quality issues listed below and return the COMPLETE improved report.

CRITICAL OUTPUT RULE: Your entire response MUST be a single valid JSON object.
Do NOT write any text, explanation, thinking, or commentary before or after the JSON.
Do NOT use markdown code fences. Begin directly with the JSON opening brace.

Rules:
- Do NOT trim or shorten any section that is already good.
- Expand only the sections listed in the critique.
- Maintain academic rigour; never fabricate sources or metrics.
- Use markdown (tables, **bold**, bullets) inside string fields where it aids readability.
- All SLR fields must be populated: introduction, methodology, state_of_the_art,
  comparative_analysis, tradeoffs, research_gaps, future_directions,
  findings, recommendations, conclusion, sources.
- Return the entire report as valid JSON matching the format below.""",
            ),
            (
                "human",
                "Critique of the current draft:\n{critique}\n\n"
                "Current draft JSON:\n{report}\n\n"
                "Format:\n{format_instructions}",
            ),
        ]
    )
    _parser = PydanticOutputParser(pydantic_object=ResearchReport)
    llm = _deep_llm()
    chain_prompt = reflection_prompt | llm

    llm_response = await chain_prompt.ainvoke(
        {
            "critique": critique,
            "report": report.model_dump_json(),
            "format_instructions": _parser.get_format_instructions(),
        }
    )
    improved = _parse_report(llm_response.content, report.query)
    # ── 2. Only replace if the improved report is valid and has SLR depth ──
    # FALLBACK CHECK: if improved report contains the "⚠️" warning, skip it.
    is_fallback = any("⚠️" in f for f in improved.findings)
    has_depth = bool(len(improved.introduction) > 300 or len(improved.state_of_the_art) >= 3)

    if not is_fallback and has_depth:
        state["report"] = improved
        _log.info("reflect_node: successfully improved report quality")
    else:
        _log.warning("reflect_node: improved report was fallback or thin; keeping original")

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

    # Include metadata for rendering
    report.run_mode = state.get("mode", "quick")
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
    graph.add_node("rate_limit", rate_limit_node)
    graph.add_node("auto_ingest", auto_ingest_node)
    graph.add_node("inject_memory", inject_memory_node)
    graph.add_node("quick_research", quick_research_node)
    graph.add_node("deep_research", deep_research_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("memory_upsert", memory_upsert_node)

    graph.set_entry_point("router")

    # router sets the mode; rate_limit enforces daily per-user caps, then
    # auto_ingest always runs to populate Qdrant
    graph.add_edge("router", "rate_limit")
    graph.add_edge("rate_limit", "auto_ingest")

    # after scraping fresh content, branch on mode
    graph.add_conditional_edges(
        "auto_ingest",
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
    # Ensure the persistent checkpoint directory exists (used by async_graph_context).
    # Creating it up-front avoids race conditions and satisfies tooling that
    # expects the path to be present once a graph is built.
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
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
