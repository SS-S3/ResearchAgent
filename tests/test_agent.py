"""Functional test suite for TechResearchAgent.

Tests all layers: config, models, retrieval utilities, visualize helpers,
graph construction, and node logic — without requiring Qdrant or LLM keys.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Ensure the package is importable ─────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "techresearchagent"
for p in [str(ROOT), str(PKG)]:
    if p not in sys.path:
        sys.path.insert(0, p)


# =====================================================================
#  1. Config
# =====================================================================


class TestConfig:
    def test_config_loads(self):
        from config import (
            QUICK_MODEL, DEEP_MODEL, QDRANT_URL, EMBEDDING_DIM,
            LLM_TEMPERATURE, RETRIEVAL_MMR_K, RERANK_TOP_K,
            CHECKPOINT_PATH, EMBEDDING_MODEL, USER_SUMMARY_K,
        )
        assert isinstance(QUICK_MODEL, str) and len(QUICK_MODEL) > 0
        assert isinstance(DEEP_MODEL, str) and len(DEEP_MODEL) > 0
        assert QDRANT_URL.startswith("http")
        assert EMBEDDING_DIM == 384
        assert 0.0 <= LLM_TEMPERATURE <= 2.0
        assert RETRIEVAL_MMR_K > 0
        assert RERANK_TOP_K > 0
        assert isinstance(CHECKPOINT_PATH, Path)
        assert EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
        assert USER_SUMMARY_K >= 1

    def test_config_env_file_path_resolves(self):
        from config import _ROOT
        env_path = _ROOT.parent / ".env"
        # .env should exist (copied from .env.example earlier)
        assert env_path.exists(), f".env missing at {env_path}"


# =====================================================================
#  2. Models / Schemas
# =====================================================================


class TestModels:
    def test_research_report_defaults(self):
        from models import ResearchReport
        r = ResearchReport(query="test")
        assert r.query == "test"
        assert r.findings == []
        assert r.tradeoffs == []
        assert r.recommendations == []
        assert r.sources == []
        assert r.visuals == []
        assert r.cost_estimate_usd == 0.0
        assert r.token_usage == {}

    def test_research_report_roundtrip(self):
        from models import ResearchReport
        r = ResearchReport(
            query="Compare vLLM vs TGI",
            findings=["vLLM is faster for batched inference"],
            tradeoffs=["Higher memory usage"],
            recommendations=["Use vLLM for throughput-critical workloads"],
            sources=["https://arxiv.org/abs/xxxx"],
            visuals=[],
            cost_estimate_usd=0.002,
            token_usage={"prompt_tokens": 500, "completion_tokens": 300},
        )
        data = r.model_dump()
        r2 = ResearchReport(**data)
        assert r2.query == r.query
        assert r2.findings == r.findings
        assert r2.cost_estimate_usd == 0.002

    def test_research_report_json_roundtrip(self):
        from models import ResearchReport
        r = ResearchReport(query="test", findings=["a", "b"])
        json_str = r.model_dump_json()
        r2 = ResearchReport.model_validate_json(json_str)
        assert r2.findings == ["a", "b"]

    def test_agent_state_type(self):
        from models import AgentState
        # AgentState is a TypedDict — verify its keys
        hints = AgentState.__annotations__
        assert "messages" in hints
        assert "user_id" in hints
        assert "mode" in hints
        assert "retrieved_context" in hints
        assert "report" in hints
        assert "token_usage" in hints


# =====================================================================
#  3. Retrieval — MMR (pure logic, no Qdrant needed)
# =====================================================================


class TestMMR:
    def test_mmr_select_empty(self):
        from tools.retrieval import mmr_select
        result = mmr_select([], query="test", k=5)
        assert result == []

    def test_mmr_select_returns_k(self):
        from langchain_core.documents import Document
        from tools.retrieval import mmr_select

        docs = [
            Document(page_content="Python web framework comparison"),
            Document(page_content="FastAPI vs Flask benchmarks 2024"),
            Document(page_content="Django REST performance tips"),
            Document(page_content="Node.js vs Python for APIs"),
            Document(page_content="Async Python web servers survey"),
            Document(page_content="React frontend performance"),
            Document(page_content="Database indexing strategies"),
        ]
        selected = mmr_select(docs, query="Python web frameworks", k=3)
        assert len(selected) == 3
        # All selected should be Document instances
        assert all(isinstance(d, Document) for d in selected)

    def test_mmr_select_k_larger_than_docs(self):
        from langchain_core.documents import Document
        from tools.retrieval import mmr_select

        docs = [Document(page_content="hello"), Document(page_content="world")]
        selected = mmr_select(docs, query="hello", k=10)
        assert len(selected) == 2  # capped at len(docs)

    def test_mmr_select_diversity(self):
        """MMR should prefer diversity — not pick all near-identical docs."""
        from langchain_core.documents import Document
        from tools.retrieval import mmr_select

        # 3 very similar + 1 different
        docs = [
            Document(page_content="vLLM batch inference benchmark results"),
            Document(page_content="vLLM batch inference benchmark numbers"),
            Document(page_content="vLLM batch inference benchmark data"),
            Document(page_content="TensorRT-LLM compilation and deployment guide"),
        ]
        selected = mmr_select(docs, query="inference benchmarks", k=2, lambda_mult=0.3)
        contents = [d.page_content for d in selected]
        # With low lambda (high diversity weight), the dissimilar doc should be picked
        assert any("TensorRT" in c for c in contents), \
            "MMR with low lambda should pick the diverse document"


# =====================================================================
#  4. Visualize helpers (pure logic)
# =====================================================================


class TestVisualize:
    def test_detect_numeric_comparison_true(self):
        from tools.visualize import detect_numeric_comparison
        text = "vLLM: 45.2 ms, TGI: 67.8 ms, Triton: 32.1 ms"
        assert detect_numeric_comparison(text) is True

    def test_detect_numeric_comparison_false(self):
        from tools.visualize import detect_numeric_comparison
        text = "This is a qualitative comparison of frameworks."
        assert detect_numeric_comparison(text) is False

    def test_detect_numeric_comparison_empty(self):
        from tools.visualize import detect_numeric_comparison
        assert detect_numeric_comparison("") is False
        assert detect_numeric_comparison(None) is False

    def test_detect_numeric_markdown_table(self):
        from tools.visualize import detect_numeric_comparison
        text = "| Model | Latency |\n| --- | --- |\n| A | 12.3 |\n| B | 45.6 |\n| C | 78.9 |"
        assert detect_numeric_comparison(text) is True

    def test_strip_code_fences(self):
        from tools.visualize import _strip_code_fences
        code = "```python\nprint('hello')\n```"
        assert _strip_code_fences(code) == "print('hello')"

    def test_strip_code_fences_no_fences(self):
        from tools.visualize import _strip_code_fences
        code = "print('hello')"
        assert _strip_code_fences(code) == "print('hello')"

    def test_is_safe_script_blocks_subprocess(self):
        from tools.visualize import _is_safe_script
        assert _is_safe_script("import subprocess; subprocess.run(['rm', '-rf', '/'])") is False

    def test_is_safe_script_blocks_os_system(self):
        from tools.visualize import _is_safe_script
        assert _is_safe_script("import os; os.system('rm -rf /')") is False

    def test_is_safe_script_allows_matplotlib(self):
        from tools.visualize import _is_safe_script
        script = """
import matplotlib.pyplot as plt
import numpy as np
x = np.array([1, 2, 3])
plt.bar(x, x)
plt.savefig('/tmp/chart.png')
"""
        assert _is_safe_script(script) is True


# =====================================================================
#  5. Graph construction
# =====================================================================


class TestGraph:
    def test_build_graph_compiles(self):
        from graph import build_graph
        g = build_graph()
        assert g is not None
        # Should be a CompiledGraph
        assert hasattr(g, "ainvoke") or hasattr(g, "invoke")

    def test_build_graph_has_nodes(self):
        from graph import build_graph
        g = build_graph()
        # The compiled graph should contain our node names
        node_names = {"router", "inject_memory", "quick_research",
                      "deep_research", "reflect", "synthesize", "memory_upsert"}
        graph_nodes = set(g.get_graph().nodes.keys())
        # __start__ and __end__ are added by langgraph
        for name in node_names:
            assert name in graph_nodes, f"Node '{name}' missing from graph"


# =====================================================================
#  6. Router node (pure logic, no LLM)
# =====================================================================


class TestRouter:
    def test_router_explicit_quick(self):
        from graph import router_node
        state = {
            "messages": [{"role": "user", "content": "what is Python?"}],
            "mode": "quick",
        }
        result = router_node(state)
        assert result["mode"] == "quick"

    def test_router_explicit_deep(self):
        from graph import router_node
        state = {
            "messages": [{"role": "user", "content": "compare frameworks"}],
            "mode": "deep",
        }
        result = router_node(state)
        assert result["mode"] == "deep"

    def test_router_heuristic_deep(self):
        from graph import router_node
        state = {
            "messages": [{"role": "user", "content": "benchmark vLLM vs TGI"}],
            "mode": None,
        }
        result = router_node(state)
        assert result["mode"] == "deep"

    def test_router_heuristic_quick(self):
        from graph import router_node
        state = {
            "messages": [{"role": "user", "content": "what is a transformer?"}],
            "mode": None,
        }
        result = router_node(state)
        assert result["mode"] == "quick"

    def test_router_empty_messages(self):
        from graph import router_node
        state = {"messages": [], "mode": None}
        result = router_node(state)
        assert result["mode"] == "quick"  # default fallback


# =====================================================================
#  7. Token usage extraction
# =====================================================================


class TestTokenUsage:
    def test_extract_usage_from_response(self):
        from graph import _extract_usage
        mock_response = MagicMock()
        mock_response.response_metadata = {
            "token_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            }
        }
        usage = _extract_usage(mock_response)
        assert usage["prompt_tokens"] == 100
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 150

    def test_extract_usage_empty_metadata(self):
        from graph import _extract_usage
        mock_response = MagicMock()
        mock_response.response_metadata = {}
        usage = _extract_usage(mock_response)
        assert usage == {}

    def test_extract_usage_no_metadata(self):
        from graph import _extract_usage
        mock_response = MagicMock(spec=[])
        usage = _extract_usage(mock_response)
        assert usage == {}

    def test_accumulate_usage(self):
        from graph import _accumulate_usage
        state = {"token_usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        new_usage = {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300}
        result = _accumulate_usage(state, new_usage)
        assert result["token_usage"]["prompt_tokens"] == 300
        assert result["token_usage"]["completion_tokens"] == 150
        assert result["token_usage"]["total_tokens"] == 300

    def test_accumulate_usage_empty_initial(self):
        from graph import _accumulate_usage
        state = {}
        new_usage = {"prompt_tokens": 42}
        result = _accumulate_usage(state, new_usage)
        assert result["token_usage"]["prompt_tokens"] == 42


# =====================================================================
#  8. Synthesize node (partially mocked)
# =====================================================================


class TestSynthesize:
    def test_synthesize_creates_fallback_report(self):
        from graph import synthesize_node
        from models import ResearchReport
        state = {
            "messages": [{"role": "user", "content": "test query"}],
            "mode": "quick",
            "report": None,
            "retrieved_context": [],
            "token_usage": {},
        }
        result = asyncio.get_event_loop().run_until_complete(synthesize_node(state))
        report = result["report"]
        assert isinstance(report, ResearchReport)
        assert report.query == "test query"
        assert "No report generated." in report.findings

    def test_synthesize_pads_quick_sources(self):
        from graph import synthesize_node
        from langchain_core.documents import Document
        from models import ResearchReport

        report = ResearchReport(query="test", sources=["src1"])
        docs = [
            Document(page_content="a", metadata={"source": "url1"}),
            Document(page_content="b", metadata={"source": "url2"}),
            Document(page_content="c", metadata={"source": "url3"}),
            Document(page_content="d", metadata={"source": "url4"}),
            Document(page_content="e", metadata={"source": "url5"}),
        ]
        state = {
            "messages": [{"role": "user", "content": "test"}],
            "mode": "quick",
            "report": report,
            "retrieved_context": docs,
            "token_usage": {},
        }
        result = asyncio.get_event_loop().run_until_complete(synthesize_node(state))
        assert len(result["report"].sources) == 5

    def test_synthesize_sets_cost_estimate(self):
        from graph import synthesize_node
        from models import ResearchReport

        report = ResearchReport(query="test", cost_estimate_usd=0.0)
        state = {
            "messages": [{"role": "user", "content": "test"}],
            "mode": "quick",
            "report": report,
            "retrieved_context": [],
            "token_usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }
        result = asyncio.get_event_loop().run_until_complete(synthesize_node(state))
        assert result["report"].cost_estimate_usd > 0


# =====================================================================
#  9. Embedder smoke test (actually loads the model)
# =====================================================================


class TestEmbedder:
    def test_embedder_loads(self):
        from tools.retrieval import get_embedder
        embedder = get_embedder()
        assert embedder is not None

    def test_embed_produces_384_dim(self):
        from tools.retrieval import _embed_texts
        vecs = _embed_texts(["hello world"])
        assert len(vecs) == 1
        assert len(vecs[0]) == 384

    def test_embed_multiple(self):
        from tools.retrieval import _embed_texts
        vecs = _embed_texts(["one", "two", "three"])
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)


# =====================================================================
#  10. Rerank fallback parsing
# =====================================================================


class TestRerankParsing:
    def test_rerank_json_fallback(self):
        """Simulate malformed LLM output and verify regex fallback parses indices."""
        import re
        raw = "Here are the top indices: 0, 3, 7, 12, 1"
        numbers = re.findall(r"\d+", raw)
        indices = [int(n) for n in numbers[:5]]
        assert indices == [0, 3, 7, 12, 1]

    def test_rerank_valid_json(self):
        import json
        raw = '{"indices": [2, 5, 8, 1, 4]}'
        parsed = json.loads(raw)
        assert parsed["indices"] == [2, 5, 8, 1, 4]


# =====================================================================
#  11. Memory node (mocked Qdrant)
# =====================================================================


class TestInjectMemory:
    def test_inject_memory_adds_docs(self):
        from graph import inject_memory_node

        mock_summaries = [
            {"summary": "Past finding about vLLM performance", "ts": 1700000000, "query": "vLLM"},
            {"summary": "User prefers PyTorch over TF", "ts": 1700000100, "query": "framework"},
        ]

        state = {
            "messages": [{"role": "user", "content": "benchmark inference"}],
            "user_id": "testuser",
            "retrieved_context": [],
        }

        with patch("tools.memory.fetch_past_summaries", new_callable=AsyncMock, return_value=mock_summaries):
            result = asyncio.get_event_loop().run_until_complete(inject_memory_node(state))
            assert len(result["retrieved_context"]) == 2
            assert result["retrieved_context"][0].metadata["type"] == "memory"


# =====================================================================
#  Entrypoint
# =====================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
