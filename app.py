"""TechResearchAgent — Claude-inspired UI (No Sidebar, Adaptive Theme).

A unified, centered research experience that supports both light and dark modes.
All controls (History, Sources, Mode) are integrated into the main page.

Run: streamlit run app.py
"""
from __future__ import annotations

import asyncio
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
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Session defaults ─────────────────────────────────────────────────
_DEFAULTS = {
    "user_id": "default",
    "history": [],
    "last_report": None,
    "mode": "quick",
    "theme": "dark",  # "dark" or "light"
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Adaptive Themes ──────────────────────────────────────────────────
THEMES = {
    "dark": {
        "bg": "#1a1612",
        "card": "#201c17",
        "card_alt": "#2a2218",
        "border": "#2e2820",
        "text": "#d4c4ae",
        "text_bright": "#f0e4d0",
        "text_dim": "#8b7d6b",
        "accent": "#d97757",
        "accent_hover": "#c4623e",
        "badge_quick_bg": "#2a2018",
        "badge_quick_fg": "#d4a855",
        "badge_deep_bg": "#1e2030",
        "badge_deep_fg": "#7c9fd4",
        "input_bg": "#1f1a14",
    },
    "light": {
        "bg": "#faf8f5",
        "card": "#ffffff",
        "card_alt": "#f9f4ee",
        "border": "#e8ddd0",
        "text": "#3d3020",
        "text_bright": "#1a1208",
        "text_dim": "#8a7560",
        "accent": "#c45e35",
        "accent_hover": "#a84a24",
        "badge_quick_bg": "#fef3e0",
        "badge_quick_fg": "#b07a10",
        "badge_deep_bg": "#e8edf8",
        "badge_deep_fg": "#3a6aaa",
        "input_bg": "#ffffff",
    }
}

def get_theme() -> dict:
    return THEMES[st.session_state.theme]

def inject_styles(t: dict):
    st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {{
        background-color: {t['bg']} !important;
        color: {t['text']} !important;
        font-family: 'Inter', sans-serif !important;
    }}
    
    .main .block-container {{
        max-width: 820px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }}

    /* CSS for hiding default Streamlit elements */
    #MainMenu, footer, header {{
        visibility: hidden;
    }}

    /* Typography */
    h1, h2, h3, p {{
        font-family: 'Inter', sans-serif !important;
        color: {t['text']} !important;
    }}
    
    .brand-title {{
        font-size: 2.2rem;
        font-weight: 700;
        color: {t['text_bright']};
        letter-spacing: -0.04em;
        margin-bottom: 0.5rem;
        text-align: center;
    }}

    /* Chat Bubbles */
    .user-bubble {{
        background-color: {t['card_alt']};
        border: 1px solid {t['border']};
        border-radius: 20px 20px 4px 20px;
        padding: 1.2rem;
        margin: 1.5rem 0 0.5rem auto;
        max-width: 85%;
        color: {t['text_bright']};
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }}
    
    .assistant-bubble {{
        background-color: {t['card']};
        border: 1px solid {t['border']};
        border-radius: 4px 20px 20px 20px;
        padding: 1.5rem;
        margin: 0.5rem 0 2rem 0;
        color: {t['text']};
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }}

    /* Component Overrides */
    .stTextArea textarea {{
        background-color: {t['input_bg']} !important;
        color: {t['text_bright']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        font-size: 1.1rem !important;
        padding: 1rem !important;
    }}
    
    .stButton button {{
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }}
    
    .stButton button[kind="primary"] {{
        background-color: {t['accent']} !important;
        border: none !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
    }}
    
    .stButton button[kind="primary"]:hover {{
        background-color: {t['accent_hover']} !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px {t['accent']}55 !important;
    }}

    /* Metric Chips */
    .metric-chip {{
        display: inline-flex;
        background: {t['card_alt']};
        border: 1px solid {t['border']};
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.8rem;
        color: {t['text_dim']};
        margin-right: 8px;
    }}
    
    /* Expander Styling */
    .stExpander {{
        background-color: transparent !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        margin-bottom: 10px !important;
    }}

    /* Mode Badge */
    .mode-badge-quick {{ background-color: {t['badge_quick_bg']}; color: {t['badge_quick_fg']}; padding: 2px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem; }}
    .mode-badge-deep {{ background-color: {t['badge_deep_bg']}; color: {t['badge_deep_fg']}; padding: 2px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem; }}

</style>
""", unsafe_allow_html=True)

# ── Helper Functions ─────────────────────────────────────────────────
def _run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()

def _get_remaining_usage(user_id: str, mode: str):
    """Return remaining-daily-request info for the user/mode, or None on failure."""
    try:
        from techresearchagent.tools.rate_limiter import get_usage
        return _run_async(get_usage(user_id=user_id or "default", mode=mode))
    except Exception:
        return None

@st.cache_resource
def _get_graph():
    from techresearchagent.graph import build_graph
    return build_graph()

# ── App Logic ────────────────────────────────────────────────────────
def main():
    theme = get_theme()
    inject_styles(theme)

    # ── Top Navbar (Floating Header) ──
    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.markdown(f'<p style="font-weight:700; color:{theme["accent"]}; font-size:1.1rem; margin:0;">🔬 TechResearchAgent</p>', unsafe_allow_html=True)
    with col_r:
        # Theme Toggle in upper right
        t_icon = "☀️" if st.session_state.theme == "dark" else "🌙"
        if st.button(t_icon, key="theme_toggle", help="Toggle Light/Dark Mode"):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()

    st.markdown("<div style='height: 3rem;'></div>", unsafe_allow_html=True)

    # ── Brand Header ──
    st.markdown(f'<p class="brand-title">How can I help you research today?</p>', unsafe_allow_html=True)
    st.markdown(f'<p style="text-align: center; color: {theme["text_dim"]}; margin-bottom: 2rem;">Research-grade synthesis with multi-model intelligence.</p>', unsafe_allow_html=True)

    # ── Main Controls Row ──
    c1, c2, c3 = st.columns([1.5, 2, 1])
    with c1:
        # Mode Toggle
        mode = st.selectbox(
            "Mode",
            ["quick", "deep"],
            index=0 if st.session_state.mode == "quick" else 1,
            format_func=lambda x: "⚡ Quick" if x == "quick" else "🔬 Deep",
            label_visibility="collapsed",
            key="main_mode_select"
        )
        st.session_state.mode = mode
        # Remaining-request caption based on the selected mode
        _usage = _get_remaining_usage(st.session_state.user_id, mode)
        if _usage is not None:
            st.caption(f"{_usage['remaining']}/{_usage['limit']} requests remaining today")
    with c2:
        user_id = st.text_input(
            "User ID",
            value=st.session_state.user_id,
            placeholder="User identity...",
            label_visibility="collapsed",
            key="user_id_input"
        )
        st.session_state.user_id = user_id or "default"
    with c3:
        # Clear Button
        if st.button("Clear Thread", use_container_width=True):
            st.session_state.history = []
            st.session_state.last_report = None
            st.rerun()

    # ── Source Ingestion (Main Page Expander) ──
    with st.expander("📁 Add Sources (Files, URLs, arXiv)", expanded=False):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            urls_input = st.text_area("Web URLs", placeholder="https://example.com...", height=80)
            arxiv_input = st.text_area("arXiv IDs", placeholder="2301.07035...", height=80)
        with t_col2:
            uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
            if st.button("Ingest Sources", use_container_width=True, type="primary"):
                _handle_ingestion(urls_input, arxiv_input, uploaded_files)

    # ── Input Area ──
    query = st.text_area(
        "Query",
        placeholder="Enter your research question (e.g., 'Compare deep learning vs symbolic AI for robotics')",
        height=140,
        label_visibility="collapsed",
        key="query_input_area"
    )

    col_btn, _ = st.columns([1, 2])
    with col_btn:
        if st.button("Research", type="primary", use_container_width=True, disabled=not query.strip()):
            _run_research(query, st.session_state.mode, st.session_state.user_id)

    # ── Conversation History (Integrated) ──
    if st.session_state.history:
        st.markdown("<hr style='border-top: 1px solid " + theme['border'] + ";'>", unsafe_allow_html=True)
        # Display in reverse chronological order
        for entry in reversed(st.session_state.history):
            _render_turn(entry['query'], entry['mode'], entry['report'], theme)

def _handle_ingestion(urls_raw, arxiv_raw, files):
    urls = [u.strip() for u in (urls_raw or "").splitlines() if u.strip()]
    arxiv_ids = [a.strip() for a in (arxiv_raw or "").splitlines() if a.strip()]
    pdf_paths = []
    if files:
        for f in files:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(f.read())
            tmp.close()
            pdf_paths.append(tmp.name)
    
    if urls or arxiv_ids or pdf_paths:
        with st.spinner("Ingesting..."):
            try:
                from techresearchagent.tools.ingest import ingest_sources
                results = _run_async(ingest_sources(
                    user_id=st.session_state.user_id,
                    urls=urls or None,
                    pdf_paths=pdf_paths or None,
                    arxiv_ids=arxiv_ids or None,
                    approved=True
                ))
                st.success(f"Successfully ingested {len(results)} sources.")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
    else:
        st.info("No sources provided.")

def _run_research(query, mode, user_id):
    with st.spinner("Researching..."):
        initial_state = {
            "messages": [{"role": "user", "content": query.strip()}],
            "user_id": user_id,
            "mode": mode,
            "retrieved_context": [],
            "ingested_sources": [],
            "report": None,
            "token_usage": {},
        }
        config = {"configurable": {"thread_id": f"{user_id}-{abs(hash(query)) % 10**8}"}}
        
        async def _invoke():
            from techresearchagent.graph import async_graph_context
            async with async_graph_context() as graph:
                return await graph.ainvoke(initial_state, config=config)

        try:
            result = _run_async(_invoke())
            report = result.get("report")
            if report:
                # Convert Pydantic to dict
                r_dict = report.model_dump() if hasattr(report, "model_dump") else dict(report)
                st.session_state.history.append({"query": query, "mode": mode, "report": r_dict})
                st.rerun()
        except Exception as e:
            from techresearchagent.tools.rate_limiter import RateLimitExceededError
            if isinstance(e, RateLimitExceededError):
                st.error(
                    f"🚫 Daily request limit reached for {e.mode} mode "
                    f"({e.used}/{e.limit} used). Please try again tomorrow or switch modes."
                )
            else:
                st.error(f"Research failed: {e}")

def _render_turn(query, mode, report, t):
    # User Question
    st.markdown(f'<div class="user-bubble">{query}</div>', unsafe_allow_html=True)
    
    # Mode Badge
    m_cls = "mode-badge-quick" if mode == "quick" else "mode-badge-deep"
    m_txt = "⚡ Quick" if mode == "quick" else "🔬 Deep"
    st.markdown(f'<div style="text-align: right; margin-bottom: 1rem;"><span class="{m_cls}">{m_txt}</span></div>', unsafe_allow_html=True)

    # Assistant Response
    st.markdown('<div class="assistant-bubble">', unsafe_allow_html=True)
    _render_report_content(report, t)
    
    # Source Pills
    sources = report.get("sources", [])
    if sources:
        st.markdown("<div style='margin-top: 1rem;'>", unsafe_allow_html=True)
        for s in sources:
            label = s[:40] + "..." if len(s) > 40 else s
            st.markdown(f"<div class='metric-chip'>🔗 {label}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Footer Metrics
    usage = report.get("token_usage", {})
    st.markdown(
        f"<div style='margin-top: 1rem; color: {t['text_dim']}; font-size: 0.8rem;'>"
        f"Cost: ${report.get('cost_estimate_usd', 0):.4f} | "
        f"Tokens: {usage.get('total_tokens', 0)} | "
        f"Sources: {len(sources)}</div>", 
        unsafe_allow_html=True
    )
    st.markdown('</div>', unsafe_allow_html=True)

def _render_report_content(report, t):
    # Determine if deep report
    is_deep = report.get("introduction") or report.get("state_of_the_art")
    
    if is_deep:
        if report.get("introduction"):
            with st.expander("📖 Introduction", expanded=True):
                st.markdown(report["introduction"])
        
        soa = report.get("state_of_the_art", [])
        if soa:
            st.markdown(f"<p style='font-weight: 600; margin-top: 1rem;'>🏛️ State of the Art</p>", unsafe_allow_html=True)
            for i, s in enumerate(soa):
                with st.expander(f"Topic {i+1}", expanded=(i==0)):
                    st.markdown(s)
        
        if report.get("comparative_analysis"):
            with st.expander("⚖️ Comparative Analysis", expanded=True):
                st.markdown(report["comparative_analysis"])

    # Common findings
    findings = report.get("findings", [])
    if findings:
        st.markdown(f"<p style='font-weight: 600; margin-top: 1rem;'>💡 Key Findings</p>", unsafe_allow_html=True)
        for i, f in enumerate(findings):
            with st.expander(f"Finding {i+1}", expanded=(i==0)):
                st.markdown(f)

    # Recommendations & Tradeoffs
    col1, col2 = st.columns(2)
    with col1:
        recs = report.get("recommendations", [])
        if recs:
            st.markdown("**🎯 Recommendations**")
            for r in recs: st.markdown(f"- {r}")
    with col2:
        tradeoffs = report.get("tradeoffs", [])
        if tradeoffs:
            st.markdown("**🔄 Trade-offs**")
            for tr in tradeoffs: st.markdown(f"- {tr}")

    # Visuals
    visuals = report.get("visuals", [])
    if visuals:
        for v in visuals:
            if isinstance(v, str) and v.startswith("data:image"):
                import base64
                img_data = v.split(",", 1)[1]
                st.image(base64.b64decode(img_data), use_container_width=True)

if __name__ == "__main__":
    main()
