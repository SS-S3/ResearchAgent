"""Live model-availability & latency smoke test.

Verifies that the configured quick/deep providers are reachable and respond.
Skipped automatically when the relevant API key is not set (so CI / keyless
environments stay green).

Run:
    python3 -m pytest tests/test_models_live.py -v -s
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "techresearchagent"
for p in [str(ROOT), str(PKG)]:
    if p not in sys.path:
        sys.path.insert(0, p)


def _has_quick_key() -> bool:
    try:
        from config import QUICK_API_KEY
        return bool(QUICK_API_KEY and not QUICK_API_KEY.startswith("PASTE_"))
    except Exception:
        return False


def _has_deep_key() -> bool:
    try:
        from config import DEEP_API_KEY
        return bool(DEEP_API_KEY and not DEEP_API_KEY.startswith("PASTE_"))
    except Exception:
        return False


@pytest.mark.skipif(not _has_quick_key(), reason="QUICK_API_KEY not set")
def test_quick_model_reachable():
    """Quick mode: verify the Groq endpoint responds with a minimal completion."""
    from graph import _quick_llm
    llm = _quick_llm()
    t0 = time.perf_counter()
    resp = llm.invoke("Reply with the single word: ok")
    dt = time.perf_counter() - t0
    assert resp is not None
    assert len(resp.content) > 0
    print(f"\n[quick] model={llm.model_name} latency={dt:.2f}s content={resp.content[:40]!r}")


@pytest.mark.skipif(not _has_deep_key(), reason="DEEP_API_KEY not set")
def test_deep_model_reachable():
    """Deep mode: verify the Fireworks endpoint responds with a minimal completion."""
    from graph import _deep_llm
    llm = _deep_llm()
    t0 = time.perf_counter()
    resp = llm.invoke("Reply with the single word: ok")
    dt = time.perf_counter() - t0
    assert resp is not None
    assert len(resp.content) > 0
    print(f"\n[deep] model={llm.model_name} latency={dt:.2f}s content={resp.content[:40]!r}")

