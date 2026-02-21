"""TechResearchAgent — Minimalistic Streamlit UI.

A simple, clean research agent interface with dual-mode (quick/deep) RAG.

Run: streamlit run app.py
"""
from __future__ import annotations

import asyncio
import base64
import sys
import tempfile
from pathlib import Path

import streamlit as st

# ── Make packages importable ─────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
for p in [str(ROOT), str(ROOT / "techresearchagent")]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="TechResearchAgent",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── CSS for minimalistic look ─────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container { padding-top: 1rem; max-width: 900px; }
    .stTextArea textarea { font-size: 16px; }
    .stButton button { width: 100%; }
    div[data-testid="stMetric"] { background: #f0f2f6; padding: 10px; border-radius: 8px; }
    .report-box { background: #fafafa; padding: 20px; border-radius: 10px; margin: 10px 0; }
    .finding-item { padding: 8px 0; border-bottom: 1px solid #eee; }
    .source-item { color: #666; font-size: 14px; }
</style>
""", unsafe_allow_html=True)

# ── Async helper ─────────────────────────────────────────────────────
def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()

# ── Session defaults ─────────────────────────────────────────────────
_DEFAULTS = {
    "user_id": "default",
    "history": [],
    "last_report": None,
    "mode": "quick",
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Load graph (cached, MemorySaver – used by tests / health checks) ─
@st.cache_resource
def _get_graph():
    from techresearchagent.graph import build_graph
    return build_graph()

# ── Main App ─────────────────────────────────────────────────────────
def main():
    # Header
    st.title("🔬 TechResearchAgent")
    st.markdown("**Dual-mode AI research assistant with RAG**")
    
    # Mode selector
    col1, col2 = st.columns([1, 3])
    with col1:
        mode = st.selectbox(
            "Mode",
            ["quick", "deep"],
            index=0 if st.session_state.mode == "quick" else 1,
            format_func=lambda m: "⚡ Quick" if m == "quick" else "🔬 Deep",
        )
        st.session_state.mode = mode
    with col2:
        user_id = st.text_input(
            "User ID",
            value=st.session_state.user_id,
            help="Namespace for memory & retrieval",
            label_visibility="collapsed",
            placeholder="Enter user ID...",
        )
        st.session_state.user_id = user_id or "default"

    st.divider()

    # Query input
    query = st.text_area(
        "Research Query",
        height=120,
        placeholder="e.g., Compare vLLM vs TGI for production inference",
    )

    # Run button
    if st.button("🚀 Research", type="primary", disabled=not query.strip()):
        _run_research(query, mode, user_id)

    # Show results
    if st.session_state.last_report:
        _render_report(st.session_state.last_report)

    # History
    if st.session_state.history:
        with st.expander("📜 History"):
            for i, entry in enumerate(reversed(st.session_state.history[-5:]), 1):
                badge = "⚡" if entry["mode"] == "quick" else "🔬"
                if st.button(f"{badge} {entry['query'][:50]}...", key=f"hist_{i}"):
                    st.session_state.last_report = entry["report"]
                    st.rerun()

def _run_research(query: str, mode: str, user_id: str):
    """Execute research using AsyncSqliteSaver-backed graph and handle errors."""
    with st.spinner(f"Running {mode} research..."):
        initial_state = {
            "messages": [{"role": "user", "content": query.strip()}],
            "user_id": user_id,
            "mode": mode,
            "retrieved_context": [],
            "ingested_sources": [],
            "report": None,
            "token_usage": {},
        }
        thread_id = f"{user_id}-{abs(hash(query)) % 10**8}"
        config = {"configurable": {"thread_id": thread_id}}

        async def _invoke():
            from techresearchagent.graph import async_graph_context
            async with async_graph_context() as graph:
                return await graph.ainvoke(initial_state, config=config)

        try:
            result = _run_async(_invoke())
            report_obj = result.get("report")
            if report_obj:
                report_dict = (
                    report_obj.model_dump()
                    if hasattr(report_obj, "model_dump")
                    else dict(report_obj)
                )
                st.session_state.last_report = report_dict
                st.session_state.history.append(
                    {"query": query, "mode": mode, "report": report_dict}
                )
                st.rerun()
            else:
                st.warning("No report generated.")
        except Exception as e:
            st.error(f"❌ Research failed: {e}")


def _render_report(report: dict):
    """Render the research report."""
    st.divider()
    st.subheader("📋 Results")
    
    # Findings
    findings = report.get("findings", [])
    if findings:
        for i, finding in enumerate(findings, 1):
            with st.expander(f"Finding {i}", expanded=(i <= 2)):
                st.markdown(finding)

    # Tradeoffs
    tradeoffs = report.get("tradeoffs", [])
    if tradeoffs:
        st.subheader("⚖️ Trade-offs")
        for t in tradeoffs:
            st.markdown(f"- {t}")

    # Recommendations
    recs = report.get("recommendations", [])
    if recs:
        st.subheader("🎯 Recommendations")
        for r in recs:
            st.markdown(f"- {r}")

    # Visuals
    visuals = report.get("visuals", [])
    if visuals:
        st.subheader("📊 Charts")
        for v in visuals:
            if isinstance(v, str) and v.startswith("data:image"):
                img_data = v.split(",", 1)[1] if "," in v else v
                try:
                    st.image(base64.b64decode(img_data), use_container_width=True)
                except Exception:
                    st.markdown(v[:200])
            else:
                st.markdown(str(v))

    # Sources
    sources = report.get("sources", [])
    if sources:
        st.subheader("📚 Sources")
        for i, src in enumerate(sources, 1):
            if isinstance(src, str) and src.startswith("http"):
                st.markdown(f"{i}. [{src}]({src})")
            else:
                st.markdown(f"{i}. {src}")

    # Metrics
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Mode", report.get("mode", st.session_state.mode).upper())
    m2.metric("Est. Cost", f"${report.get('cost_estimate_usd', 0):.4f}")
    usage = report.get("token_usage", {})
    m3.metric("Tokens", f"{usage.get('total_tokens', 0):,}")

# ── Sidebar for settings ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Source ingestion (deep mode)
    st.subheader("📥 Ingest Sources")
    if st.session_state.mode == "quick":
        st.caption("Use Deep mode for ingestion")
    else:
        urls_input = st.text_area("Web URLs", height=60)
        arxiv_input = st.text_area("arXiv IDs", height=60)
        uploaded_pdfs = st.file_uploader("PDFs", type=["pdf"], accept_multiple_files=True)
        
        if st.button("Ingest", use_container_width=True):
            urls = [u.strip() for u in (urls_input or "").splitlines() if u.strip()]
            arxiv_ids = [a.strip() for a in (arxiv_input or "").splitlines() if a.strip()]
            pdf_paths = []
            if uploaded_pdfs:
                for f in uploaded_pdfs:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                    tmp.write(f.read())
                    tmp.close()
                    pdf_paths.append(tmp.name)

            if urls or arxiv_ids or pdf_paths:
                try:
                    from techresearchagent.tools.ingest import ingest_sources
                    ingested = _run_async(
                        ingest_sources(
                            user_id=st.session_state.user_id,
                            urls=urls or None,
                            pdf_paths=pdf_paths or None,
                            arxiv_ids=arxiv_ids or None,
                            approved=True,
                        )
                    )
                    st.success(f"✓ Ingested {len(ingested)} source(s)")
                except Exception as e:
                    st.error(f"Ingest failed: {e}")
            else:
                st.warning("Add at least one source")

    st.divider()
    st.caption("v1.0 • TechResearchAgent")

if __name__ == "__main__":
    main()

