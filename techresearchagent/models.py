"""Core schemas for TechResearchAgent state and outputs."""
from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph import add_messages
from pydantic import BaseModel, Field


class ResearchReport(BaseModel):
    """Structured research synthesis returned in both quick and deep modes."""

    query: str = Field(..., description="Original user question.")
    findings: List[str] = Field(
        default_factory=list,
        description="Key findings or insights distilled for the user.",
    )
    tradeoffs: List[str] = Field(
        default_factory=list,
        description="Notable trade-offs, caveats, or design considerations.",
    )
    recommendations: List[str] = Field(
        default_factory=list,
        description="Actionable next steps or design recommendations.",
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Human-readable source attributions (URLs, arXiv IDs, titles).",
    )
    visuals: List[str] = Field(
        default_factory=list,
        description="Base64-encoded images or textual descriptions of generated charts.",
    )
    cost_estimate_usd: float = Field(
        0.0,
        description="Estimated USD cost for the end-to-end query (LLM + tools).",
    )
    token_usage: Dict[str, int] = Field(
        default_factory=dict,
        description="Token usage by component (e.g., prompt_tokens, completion_tokens).",
    )


class AgentState(TypedDict):
    """Single-source-of-truth state carried through the LangGraph."""

    messages: Annotated[List[dict], add_messages]
    user_id: str
    mode: Literal["quick", "deep"]
    retrieved_context: List[Document]
    ingested_sources: List[str]
    report: Optional[ResearchReport]
    token_usage: Dict[str, int]
