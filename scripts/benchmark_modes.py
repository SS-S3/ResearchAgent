#!/usr/bin/env python3
"""Benchmark quick vs deep mode model optimisation.

Measures latency, token usage, and estimated cost for a sample query through
both the quick and deep LLM paths.  Uses the real providers when keys are set
in ``.env``; otherwise runs in a structural mock mode that exercises the same
code paths but with a canned LLM response (no network).

Run:
    python3 scripts/benchmark_modes.py [--query "your question"] [--iterations N]

Prints a table comparing quick vs deep: model, latency, prompt/completion/total
tokens, and estimated cost.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "techresearchagent"
for p in [str(ROOT), str(PKG)]:
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_config():
    from config import (
        DEEP_API_KEY, DEEP_MODEL, QUICK_API_KEY, QUICK_MODEL,
        LLM_TEMPERATURE_QUICK, LLM_TEMPERATURE_DEEP,
        QUICK_MAX_TOKENS, DEEP_MAX_TOKENS,
    )
    return {
        "quick_key": QUICK_API_KEY,
        "deep_key": DEEP_API_KEY,
        "quick_model": QUICK_MODEL,
        "deep_model": DEEP_MODEL,
        "temp_quick": LLM_TEMPERATURE_QUICK,
        "temp_deep": LLM_TEMPERATURE_DEEP,
        "max_tokens_quick": QUICK_MAX_TOKENS,
        "max_tokens_deep": DEEP_MAX_TOKENS,
    }


# Rough per-1K-token pricing (USD) — update to match provider rate cards.
# Groq llama-3.3-70b: ~$0.59/M input, $0.79/M output
# Fireworks deepseek-v3: ~$0.90/M input, $0.90/M output
PRICING = {
    "quick": {"input_per_1k": 0.00059, "output_per_1k": 0.00079},
    "deep": {"input_per_1k": 0.00090, "output_per_1k": 0.00090},
}


def _estimate_cost(prompt_tokens: int, completion_tokens: int, mode: str) -> float:
    p = PRICING.get(mode, PRICING["quick"])
    return (prompt_tokens / 1000) * p["input_per_1k"] + (completion_tokens / 1000) * p["output_per_1k"]


async def _bench_llm(mode: str, query: str) -> dict:
    """Invoke the actual _quick_llm / _deep_llm factory and time it."""
    from graph import _quick_llm, _deep_llm

    llm = _quick_llm() if mode == "quick" else _deep_llm()

    # Minimal prompt — simulate the synthesis call shape without RAG overhead.
    prompt = (
        f"Answer in under 150 words (quick) / 400 words (deep). "
        f"Query: {query}\nReturn plain text only."
    )

    t0 = time.perf_counter()
    try:
        resp = await llm.ainvoke(prompt)
    except Exception as e:
        return {"mode": mode, "error": str(e), "latency_s": time.perf_counter() - t0}

    dt = time.perf_counter() - t0

    usage = {}
    if hasattr(resp, "response_metadata"):
        usage = (resp.response_metadata or {}).get("token_usage", {}) or {}

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total = usage.get("total_tokens", prompt_tokens + completion_tokens)

    return {
        "mode": mode,
        "model": llm.model_name,
        "latency_s": round(dt, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
        "est_cost_usd": round(_estimate_cost(prompt_tokens, completion_tokens, mode), 6),
        "output_chars": len(resp.content),
    }


async def _bench_structural(query: str) -> list:
    """Structural mock benchmark — verifies config wiring without network."""
    from graph import _quick_llm, _deep_llm

    # Exercise factory construction (no network) and report configured params.
    q = _quick_llm()
    d = _deep_llm()
    return [
        {
            "mode": "quick",
            "model": q.model_name,
            "temperature": q.temperature,
            "max_tokens": q.max_tokens,
            "latency_s": "n/a (mock)",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "est_cost_usd": "n/a (mock)",
            "output_chars": 0,
        },
        {
            "mode": "deep",
            "model": d.model_name,
            "temperature": d.temperature,
            "max_tokens": d.max_tokens,
            "latency_s": "n/a (mock)",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "est_cost_usd": "n/a (mock)",
            "output_chars": 0,
        },
    ]


def _print_results(results: list[dict]) -> None:
    headers = ["mode", "model", "latency_s", "prompt_tok", "comp_tok", "total_tok", "est_cost_usd", "out_chars"]
    widths = {h: max(len(h), *(len(str(r.get(h, ""))) for r in results)) for h in headers}

    def row(r):
        return "  ".join(str(r.get(h, "")).ljust(widths[h]) for h in headers)

    print("\n" + "═" * (sum(widths.values()) + 2 * len(headers)))
    print(row({h: h for h in headers}))
    print("─" * (sum(widths.values()) + 2 * len(headers)))
    for r in results:
        print(row(r))
    print("═" * (sum(widths.values()) + 2 * len(headers)))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark quick vs deep mode model optimisation.")
    parser.add_argument("--query", default="Compare vLLM vs TensorRT-LLM for production inference serving")
    parser.add_argument("--iterations", type=int, default=1, help="Number of LLM calls per mode (live mode only).")
    args = parser.parse_args()

    cfg = _load_config()
    print(f"⚙️  Config: quick={cfg['quick_model']} (temp={cfg['temp_quick']}, max_tokens={cfg['max_tokens_quick']})")
    print(f"⚙️  Config: deep={cfg['deep_model']} (temp={cfg['temp_deep']}, max_tokens={cfg['max_tokens_deep']})")

    has_live = bool(
        (cfg["quick_key"] and not cfg["quick_key"].startswith("PASTE_"))
        or (cfg["deep_key"] and not cfg["deep_key"].startswith("PASTE_"))
    )

    if not has_live:
        print("\n⚠️  No live API keys detected — running STRUCTURAL mock benchmark (no network).")
        results = await _bench_structural(args.query)
        _print_results(results)
        print("\nTo run a live benchmark, add your Groq/Fireworks keys to .env and re-run.")
        return

    print(f"\n🔍 Benchmarking query: {args.query!r}\n")

    results = []
    for mode in ("quick", "deep"):
        for i in range(max(1, args.iterations)):
            r = await _bench_llm(mode, args.query)
            r["iter"] = i + 1
            results.append(r)
            status = "✓" if "error" not in r else f"✗ {r['error']}"
            print(f"  {mode.upper()} iter {i+1}: {status}")

    _print_results(results)

    # Summary
    quick_ok = [r for r in results if r["mode"] == "quick" and "error" not in r]
    deep_ok = [r for r in results if r["mode"] == "deep" and "error" not in r]

    print("\n── Summary ──")
    if quick_ok:
        avg_lat = sum(r["latency_s"] for r in quick_ok) / len(quick_ok)
        avg_tok = sum(r["total_tokens"] for r in quick_ok) / len(quick_ok)
        avg_cost = sum(r["est_cost_usd"] for r in quick_ok) / len(quick_ok)
        print(f"  Quick:  avg latency={avg_lat:.2f}s | avg tokens={avg_tok:.0f} | avg cost=${avg_cost:.6f}")
    if deep_ok:
        avg_lat = sum(r["latency_s"] for r in deep_ok) / len(deep_ok)
        avg_tok = sum(r["total_tokens"] for r in deep_ok) / len(deep_ok)
        avg_cost = sum(r["est_cost_usd"] for r in deep_ok) / len(deep_ok)
        print(f"  Deep:   avg latency={avg_lat:.2f}s | avg tokens={avg_tok:.0f} | avg cost=${avg_cost:.6f}")


if __name__ == "__main__":
    asyncio.run(main())

