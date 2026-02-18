"""TechResearchAgent — Streamlit UI.

Launch:
    streamlit run app.py
"""
from __future__ import annotations

import asyncio
import base64
import sys
import tempfile
import traceback
from pathlib import Path

import streamlit as st

# ── Make packages importable ─────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
for p in [str(ROOT), str(ROOT / "techresearchagent")]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Page config (must be first Streamlit call) ───────────────────────
st.set_page_config(
    page_title="TechResearchAgent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tweaks ───────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stMetric { text-align: center; }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Async helper (works reliably inside Streamlit) ───────────────────

def _run_async(coro):
    """Run an async coroutine from Streamlit's sync context."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ── Session-state defaults ───────────────────────────────────────────

_DEFAULTS = {
    "user_id": "default",
    "history": [],
    "last_report": None,
    "graph": None,
    "config_ok": None,          # tri-state: None=unchecked, True/False
    "config_errors": [],
    "qdrant_ok": None,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Lazy imports behind checks ───────────────────────────────────────

@st.cache_resource(show_spinner="Building agent graph …")
def _get_graph():
    from graph import build_graph
    return build_graph()


def _check_config():
    """Validate env vars / .env, return (ok: bool, errors: list[str])."""
    errors = []
    try:
        from config import QUICK_API_KEY, DEEP_API_KEY, OPENAI_API_KEY
    except Exception as exc:
        return False, [f"Config import failed: {exc}"]

    has_quick = bool(QUICK_API_KEY) and not QUICK_API_KEY.startswith("gsk_your")
    has_deep = bool(DEEP_API_KEY) and not DEEP_API_KEY.startswith("fw_your")
    has_fallback = bool(OPENAI_API_KEY)

    if not (has_quick or has_fallback):
        errors.append("No Quick-mode API key. Set **QUICK_API_KEY** (Groq) or **OPENAI_API_KEY** in `.env`.")
    if not (has_deep or has_fallback):
        errors.append("No Deep-mode API key. Set **DEEP_API_KEY** (Fireworks) or **OPENAI_API_KEY** in `.env`.")
    return (len(errors) == 0), errors


def _check_qdrant():
    """Attempt a lightweight Qdrant ping."""
    try:
        from tools.retrieval import get_qdrant
        client = get_qdrant()
        client.get_collections()          # lightweight RPC
        return True, ""
    except Exception as exc:
        return False, str(exc)


# ═══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🔬 TechResearchAgent")

    # ── User / mode ──────────────────────────────────────────────────
    user_id = st.text_input(
        "User ID",
        value=st.session_state.user_id,
        help="Namespaces memory & retrieval per user.",
    )
    st.session_state.user_id = user_id

    mode = st.radio(
        "Research Mode",
        ["quick", "deep"],
        index=0,
        format_func=lambda m: "⚡ Quick  (<30 s)" if m == "quick" else "🔬 Deep  (<3 min)",
        horizontal=True,
    )

    st.divider()

    # ── Health checks ────────────────────────────────────────────────
    with st.expander("🩺 System Status", expanded=st.session_state.config_ok is None):

        if st.button("Run checks", use_container_width=True):
            with st.spinner("Checking …"):
                ok, errs = _check_config()
                st.session_state.config_ok = ok
                st.session_state.config_errors = errs

                q_ok, q_err = _check_qdrant()
                st.session_state.qdrant_ok = q_ok
                if not q_ok:
                    st.session_state.config_errors.append(f"Qdrant unreachable: {q_err}")

        if st.session_state.config_ok is True and st.session_state.qdrant_ok is True:
            st.success("All systems go ✓")
        elif st.session_state.config_ok is not None:
            for e in st.session_state.config_errors:
                st.error(e, icon="⚠️")
            if not st.session_state.qdrant_ok:
                st.info("Start Qdrant → `docker run -p 6333:6333 qdrant/qdrant`")
            if not st.session_state.config_ok:
                st.info("Copy `.env.example` → `.env` and add your API keys.")
        else:
            st.caption("Click **Run checks** to validate configuration.")

    st.divider()

    # ── Source ingestion (deep only) ─────────────────────────────────
    st.subheader("📥 Ingest Sources")
    if mode == "quick":
        st.caption("Source ingestion available in **Deep** mode only.")
    else:
        with st.expander("Add URLs"):
            urls_input = st.text_area("Web URLs (one per line)", height=80, key="urls_input")
        with st.expander("Add arXiv IDs"):
            arxiv_input = st.text_area("arXiv IDs (one per line)", height=60, key="arxiv_input")
        with st.expander("Upload PDFs"):
            uploaded_pdfs = st.file_uploader(
                "PDF files", type=["pdf"], accept_multiple_files=True, key="pdf_upload",
            )

        if st.button("✅ Approve & Ingest", type="secondary", use_container_width=True):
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
                with st.spinner("Ingesting sources …"):
                    try:
                        from tools.ingest import ingest_sources
                        ingested = _run_async(
                            ingest_sources(
                                user_id=user_id,
                                urls=urls or None,
                                pdf_paths=pdf_paths or None,
                                arxiv_ids=arxiv_ids or None,
                                approved=True,
                            )
                        )
                        if ingested:
                            st.success(f"Ingested {len(ingested)} source(s)")
                            for src in ingested:
                                st.caption(f"  • {src}")
                        else:
                            st.warning("No content extracted from the provided sources.")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")
            else:
                st.warning("Provide at least one URL, arXiv ID, or PDF.")

    st.divider()

    # ── Token / cost summary ─────────────────────────────────────────
    st.subheader("💰 Last Query Cost")
    if st.session_state.last_report:
        rpt = st.session_state.last_report
        st.metric("Est. Cost (USD)", f"${rpt.get('cost_estimate_usd', 0):.4f}")
        usage = rpt.get("token_usage", {})
        if usage:
            c1, c2 = st.columns(2)
            c1.metric("Prompt", f"{usage.get('prompt_tokens', 0):,}")
            c2.metric("Completion", f"{usage.get('completion_tokens', 0):,}")
    else:
        st.caption("Run a query to see cost estimates.")

    st.divider()
    st.caption("v1.0 — signal, continuity, depth.")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ═══════════════════════════════════════════════════════════════════════

st.header("Research", divider="rainbow")

query = st.text_area(
    "What would you like to research?",
    height=100,
    placeholder="e.g. Compare transformer inference frameworks for production (vLLM vs TGI vs Triton)",
)

run_btn = st.button("🚀 Research", type="primary", disabled=not query.strip())

# ── Run ──────────────────────────────────────────────────────────────
if run_btn and query.strip():
    # Pre-flight: quick sanity checks
    ok, errs = _check_config()
    if not ok:
        for e in errs:
            st.error(e, icon="⚠️")
        st.info("Fix the above and try again. See `.env.example` for required variables.")
        st.stop()

    q_ok, q_err = _check_qdrant()
    if not q_ok:
        st.error(f"Qdrant unreachable: {q_err}", icon="⚠️")
        st.info("Start Qdrant: `docker run -p 6333:6333 qdrant/qdrant`")
        st.stop()

    try:
        graph = _get_graph()
    except Exception as e:
        st.error(f"Failed to build agent graph: {e}")
        st.stop()

    label = "⚡ Quick" if mode == "quick" else "🔬 Deep"
    with st.status(f"Running {label} research …", expanded=True) as status:
        st.write("🔀 Routing query …")

        initial_state = {
            "messages": [{"role": "user", "content": query.strip()}],
            "user_id": user_id,
            "mode": mode,
            "retrieved_context": [],
            "ingested_sources": [],
            "report": None,
            "token_usage": {},
        }

        try:
            thread_id = f"{user_id}-{abs(hash(query)) % 10**8}"
            config = {"configurable": {"thread_id": thread_id}}
            result = _run_async(graph.ainvoke(initial_state, config=config))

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
                status.update(label="✅ Research complete!", state="complete")
            else:
                st.warning("The agent completed but produced no report.")
                status.update(label="⚠️ Empty report", state="error")
                st.stop()

        except Exception as exc:
            st.error(f"Research failed: {exc}")
            with st.expander("Traceback"):
                st.code(traceback.format_exc())
            status.update(label="❌ Error", state="error")
            st.stop()

# ── Render report ────────────────────────────────────────────────────

if st.session_state.last_report:
    report = st.session_state.last_report

    # — Findings —
    st.subheader("📋 Findings")
    findings = report.get("findings", [])
    if findings:
        for i, finding in enumerate(findings, 1):
            with st.expander(f"Finding {i}", expanded=(i <= 3)):
                st.markdown(finding)
    else:
        st.info("No findings returned.")

    # — Tradeoffs —
    tradeoffs = report.get("tradeoffs", [])
    if tradeoffs:
        st.subheader("⚖️ Trade-offs")
        for t in tradeoffs:
            st.markdown(f"- {t}")

    # — Recommendations —
    recs = report.get("recommendations", [])
    if recs:
        st.subheader("🎯 Recommendations")
        for r in recs:
            st.markdown(f"- {r}")

    # — Visuals —
    visuals = report.get("visuals", [])
    if visuals:
        st.subheader("📊 Visualizations")
        for v in visuals:
            if isinstance(v, str) and v.startswith("data:image"):
                img_data = v.split(",", 1)[1] if "," in v else v
                try:
                    st.image(base64.b64decode(img_data), use_container_width=True)
                except Exception:
                    st.markdown(v[:200] + "…")
            else:
                st.markdown(str(v))

    # — Sources —
    sources = report.get("sources", [])
    if sources:
        st.subheader("📚 Sources")
        for i, src in enumerate(sources, 1):
            if isinstance(src, str) and src.startswith("http"):
                st.markdown(f"{i}. [{src}]({src})")
            else:
                st.markdown(f"{i}. {src}")

    # — Metrics strip —
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mode", mode.upper())
    m2.metric("Est. Cost", f"${report.get('cost_estimate_usd', 0):.4f}")
    usage = report.get("token_usage", {})
    m3.metric("Prompt Tokens", f"{usage.get('prompt_tokens', 0):,}")
    m4.metric("Completion Tokens", f"{usage.get('completion_tokens', 0):,}")

# ── Session history ──────────────────────────────────────────────────

if st.session_state.history:
    with st.expander(f"📜 Session History ({len(st.session_state.history)} queries)", expanded=False):
        for i, entry in enumerate(reversed(st.session_state.history), 1):
            badge = "⚡" if entry["mode"] == "quick" else "🔬"
            st.markdown(f"**{i}.** {badge} {entry['query'][:120]}")
            if st.button(f"Load report #{i}", key=f"hist_{i}"):
                st.session_state.last_report = entry["report"]
                st.rerun()
