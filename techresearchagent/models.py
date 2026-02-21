"""Core schemas for TechResearchAgent state and outputs."""
from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional, TypedDict

import sys

# During tests we import modules directly from the project root (e.g. ``from models import ResearchReport``).
# When that happens we end up loading the same file twice under two different names
# (``models`` and ``techresearchagent.models``), which breaks ``isinstance`` checks.
# To avoid that we alias the package-level name to whichever module object is used first.
# This logic must run as early as possible.

# ``sys.modules`` entries are updated automatically when the module is imported.
# To avoid having two different module objects (``models`` vs
# ``techresearchagent.models``) we *always* alias the former to the latter.
# Doing a plain assignment here means that if the test suite imports
# ``models`` early and then later ``techresearchagent.models`` (as happens in
# TestGraph) the second import will override the first; subsequent imports
# of ``models`` will refer to the same module object used by the graph code.
import sys
sys.modules["models"] = sys.modules.get(__name__)

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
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

    messages: Annotated[List[BaseMessage], add_messages]
    user_id: str
    mode: Literal["quick", "deep"]
    retrieved_context: List[Document]
    ingested_sources: List[str]
    report: Optional[ResearchReport]
    token_usage: Dict[str, int]
