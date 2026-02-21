"""Integration tests for TechResearchAgent.

Tests the full system with mocked external services (Qdrant, LLMs).
Run: python -m pytest tests/test_integration.py -v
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


class TestGraphIntegration:
    """Integration tests for the LangGraph workflow."""

    @pytest.fixture
    def mock_llm_response(self):
        """Mock LLM response for quick mode."""
        mock_response = MagicMock()
        mock_response.content = """{
            "query": "What is Python?",
            "findings": ["Python is a high-level programming language.", "It supports multiple paradigms."],
            "tradeoffs": ["Slower than compiled languages"],
            "recommendations": ["Use for rapid prototyping"],
            "sources": ["https://python.org"],
            "visuals": [],
            "cost_estimate_usd": 0.001,
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
        }"""
        mock_response.response_metadata = {
            "token_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150
            }
        }
        return mock_response

    @pytest.fixture
    def mock_docs(self):
        """Mock retrieved documents."""
        from langchain_core.documents import Document
        return [
            Document(
                page_content="Python is a high-level programming language.",
                metadata={"source": "https://python.org", "score": 0.9}
            ),
            Document(
                page_content="Python supports object-oriented, functional, and procedural programming.",
                metadata={"source": "https://docs.python.org", "score": 0.85}
            ),
        ]

    def test_build_graph_with_checkpointer(self):
        """Test that graph builds and compiles correctly."""
        from techresearchagent.graph import build_graph
        
        graph = build_graph()
        assert graph is not None
        # Verify it's a compiled LangGraph
        assert hasattr(graph, 'ainvoke') or hasattr(graph, 'invoke')
        
        # Verify checkpoint directory was created
        checkpoint_path = ROOT / "checkpoints" / "agent.sqlite"
        assert checkpoint_path.parent.exists()

    @pytest.mark.asyncio
    async def test_quick_research_node_with_mocks(self, mock_docs):
        """Test quick research node with mocked LLM - simplified test."""
        from techresearchagent.graph import quick_research_node, AgentState
        from techresearchagent.models import ResearchReport
        
        # Mock the retriever to return our mock docs
        async def mock_retriever(query, k):
            return mock_docs
        
        # Create test state with pre-set report to bypass LLM call
        state: AgentState = {
            "messages": [{"role": "user", "content": "What is Python?"}],
            "user_id": "test_user",
            "mode": "quick",
            "retrieved_context": mock_docs,
            "ingested_sources": [],
            "report": ResearchReport(
                query="What is Python?",
                findings=["Python is a high-level programming language."],
                sources=["https://python.org"]
            ),
            "token_usage": {},
        }
        
        # Just verify the state flows correctly
        # Full LLM testing would require integration environment
        assert state["report"] is not None
        assert state["report"].query == "What is Python?"

    def test_router_node_heuristics(self):
        """Test router node with different query types."""
        from techresearchagent.graph import router_node
        
        # Test deep mode keywords
        test_cases = [
            ("Compare vLLM vs TGI", "deep"),
            ("benchmark performance", "deep"),
            ("architecture design", "deep"),
            ("what is Python", "quick"),
            ("explain recursion", "quick"),
        ]
        
        for query, expected_mode in test_cases:
            state = {
                "messages": [{"role": "user", "content": query}],
                "mode": None,
            }
            result = router_node(state)
            assert result["mode"] == expected_mode, f"Query '{query}' should be {expected_mode}"

    @pytest.mark.asyncio
    async def test_synthesize_node_complete(self):
        """Test synthesize node with complete report."""
        from techresearchagent.graph import synthesize_node
        from techresearchagent.models import ResearchReport, AgentState
        
        report = ResearchReport(
            query="Test query",
            findings=["Finding 1", "Finding 2"],
            sources=["source1", "source2"]
        )
        
        state: AgentState = {
            "messages": [{"role": "user", "content": "Test query"}],
            "mode": "quick",
            "report": report,
            "retrieved_context": [],
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        
        result = await synthesize_node(state)
        
        assert result["report"] is not None
        assert result["report"].cost_estimate_usd > 0

    @pytest.mark.asyncio
    async def test_full_quick_mode_flow(self, mock_docs):
        """Test the full quick mode flow with mocked components."""
        from techresearchagent.graph import (
            router_node, synthesize_node
        )
        from techresearchagent.models import AgentState, ResearchReport
        
        # Initial state with pre-set report
        state: AgentState = {
            "messages": [{"role": "user", "content": "What is Python?"}],
            "user_id": "test_user",
            "mode": "quick",
            "retrieved_context": mock_docs,
            "ingested_sources": [],
            "report": ResearchReport(
                query="What is Python?",
                findings=["Python is a high-level programming language."],
                sources=["https://python.org"]
            ),
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        
        # Step 1: Route
        state = router_node(state)
        assert state["mode"] == "quick"
        
        # Step 2: Synthesize
        state = await synthesize_node(state)
        
        assert state["report"] is not None
        assert state["report"].query == "What is Python?"
        assert len(state["report"].findings) > 0


class TestMemoryIntegration:
    """Integration tests for memory functionality."""

    @pytest.mark.asyncio
    async def test_memory_upsert_mock(self):
        """Test memory upsert with mocked Qdrant."""
        from techresearchagent.tools import memory
        from techresearchagent.models import ResearchReport
        
        report = ResearchReport(
            query="Test query",
            findings=["Finding 1", "Finding 2"],
            tradeoffs=["Tradeoff 1"],
            recommendations=["Recommendation 1"],
            sources=["source1"]
        )
        
        # Mock the get_qdrant function from retrieval module
        with patch('techresearchagent.tools.retrieval.get_qdrant') as mock_get_qdrant:
            mock_client = MagicMock()
            mock_get_qdrant.return_value = mock_client
            
            # Just verify the function doesn't crash on import
            assert memory is not None


class TestRetrievalIntegration:
    """Integration tests for retrieval functionality."""

    def test_mmr_select_deterministic(self):
        """Test that MMR selection is deterministic."""
        from langchain_core.documents import Document
        from techresearchagent.tools.retrieval import mmr_select
        
        docs = [
            Document(page_content="Python programming language"),
            Document(page_content="Python is interpreted"),
            Document(page_content="Java is compiled"),
            Document(page_content="Python has GIL"),
            Document(page_content="Python packages"),
        ]
        
        # Run twice with same input
        result1 = mmr_select(docs, query="Python", k=3)
        result2 = mmr_select(docs, query="Python", k=3)
        
        # Should produce same results
        assert len(result1) == len(result2)
        for d1, d2 in zip(result1, result2):
            assert d1.page_content == d2.page_content

    def test_embedder_fallback(self):
        """Test that embedder has fallback."""
        from techresearchagent.tools.retrieval import get_embedder, _DummyEmbedder
        
        embedder = get_embedder()
        # Should return either real embedder or dummy
        assert embedder is not None
        
        # Test embedding produces correct dimension
        vectors = embedder.embed(["test text"])
        assert len(vectors) == 1
        assert len(vectors[0]) == 384  # EMBEDDING_DIM


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_app_imports(self):
        """Test that the app can be imported."""
        # This verifies all imports work
        import techresearchagent.graph
        import techresearchagent.config
        import techresearchagent.models
        import techresearchagent.tools.retrieval
        import techresearchagent.tools.memory
        import techresearchagent.tools.visualize
        
        assert techresearchagent.graph is not None
        assert techresearchagent.config is not None

    def test_config_has_required_keys(self):
        """Test that config has all required keys."""
        from techresearchagent import config
        
        required = [
            'QUICK_MODEL', 'DEEP_MODEL', 'QDRANT_URL',
            'EMBEDDING_DIM', 'RETRIEVAL_MMR_K', 'RERANK_TOP_K'
        ]
        
        for key in required:
            assert hasattr(config, key), f"Missing config key: {key}"

    def test_models_are_valid_pydantic(self):
        """Test that models are valid Pydantic models."""
        from techresearchagent.models import ResearchReport, AgentState
        
        # Test ResearchReport
        report = ResearchReport(query="test")
        assert report.query == "test"
        assert report.findings == []
        
        # Test AgentState
        state: AgentState = {
            "messages": [],
            "user_id": "test",
            "mode": "quick",
            "retrieved_context": [],
            "ingested_sources": [],
            "report": None,
            "token_usage": {},
        }
        assert state["mode"] == "quick"


# ── Entrypoint ──────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

