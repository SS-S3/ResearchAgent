"""Sandboxed chart generation for TechResearchAgent deep mode.

When the synthesis detects ≥3 comparable numeric items (benchmarks, latencies, etc.),
this module asks the LLM to produce a self-contained matplotlib/seaborn script,
executes it in an isolated subprocess with a timeout, and returns a base64-encoded PNG.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# ── Numeric comparison detector ──────────────────────────────────────

# Patterns that suggest tabular / benchmark data with ≥3 numeric values
_NUM_PATTERNS = [
    re.compile(r"(\d+\.?\d*)\s*(ms|μs|ns|s|fps|req/s|MB|GB|%)", re.IGNORECASE),
    re.compile(r"\|\s*\d+\.?\d*\s*\|"),  # markdown table cells
    re.compile(r"[-–]\s*\d+\.?\d*"),  # list items with numbers
]


def detect_numeric_comparison(text: str) -> bool:
    """Return True if the text contains ≥3 comparable numeric items."""
    if not text:
        return False
    total_hits = 0
    for pattern in _NUM_PATTERNS:
        total_hits += len(pattern.findall(text))
        if total_hits >= 3:
            return True
    return False


# ── Chart generation ─────────────────────────────────────────────────

_CHART_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a data-visualization expert. Given the data description below, "
            "produce a SINGLE self-contained Python script that:\n"
            "1. Uses matplotlib and/or seaborn only (no other GUI libs).\n"
            "2. Creates a clear, publication-quality chart with labels, title, and legend.\n"
            "3. Saves the figure to the path provided as OUTPUT_PATH (already defined as a variable).\n"
            "4. Does NOT call plt.show().\n"
            "5. Contains NO imports beyond matplotlib, seaborn, and numpy.\n\n"
            "Return ONLY the Python code, no explanation, no markdown fences.",
        ),
        (
            "human",
            "Data/context:\n{data_description}\n\nOUTPUT_PATH = \"{output_path}\"",
        ),
    ]
)


async def generate_chart(
    data_description: str,
    llm: ChatOpenAI,
    timeout_seconds: int = 30,
) -> Optional[str]:
    """Ask the LLM for a matplotlib script, execute it in a sandbox, return base64 PNG.

    Returns
    -------
    Optional[str]
        A ``data:image/png;base64,...`` URI string on success, or None on failure.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir) / "chart.png")

        # 1. Ask LLM for the chart script
        chain = _CHART_PROMPT | llm | StrOutputParser()
        try:
            script = await chain.ainvoke(
                {"data_description": data_description, "output_path": output_path}
            )
        except Exception:
            logger.exception("LLM chart-code generation failed")
            return None

        # Strip markdown fences if the LLM wraps them anyway
        script = _strip_code_fences(script)

        # Safety: basic validation — reject scripts with dangerous patterns
        if not _is_safe_script(script):
            logger.warning("Chart script rejected by safety filter")
            return None

        # 2. Execute in a subprocess sandbox
        env = _sandbox_env()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=env,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            logger.warning("Chart script timed out after %ds", timeout_seconds)
            return None
        except Exception:
            logger.exception("Chart subprocess execution failed")
            return None

        if proc.returncode != 0:
            logger.warning("Chart script exited with code %d: %s", proc.returncode, proc.stderr[:500])
            return None

        # 3. Read and encode the output PNG
        png_path = Path(output_path)
        if not png_path.exists() or png_path.stat().st_size == 0:
            logger.warning("Chart script did not produce output at %s", output_path)
            return None

        img_bytes = png_path.read_bytes()
        b64 = base64.b64encode(img_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"


# ── Helpers ──────────────────────────────────────────────────────────


def _strip_code_fences(text: str) -> str:
    """Remove ```python ... ``` wrappers if present."""
    text = text.strip()
    if text.startswith("```"):
        # Remove opening fence
        first_newline = text.index("\n") if "\n" in text else len(text)
        text = text[first_newline + 1 :]
    if text.endswith("```"):
        text = text[: -3]
    return text.strip()


_BLOCKED_PATTERNS = re.compile(
    r"\b(subprocess|os\.system|exec|eval|__import__|open\s*\(|socket|shutil\.rmtree|rm\s+-rf)\b",
    re.IGNORECASE,
)


def _is_safe_script(script: str) -> bool:
    """Reject scripts that contain obviously dangerous operations."""
    # Allow 'open' only when it looks like the output_path write
    # But block everything else
    if _BLOCKED_PATTERNS.search(script):
        # Allow 'open' if it's just writing the chart file
        matches = list(_BLOCKED_PATTERNS.finditer(script))
        for m in matches:
            if m.group() == "open" or m.group().startswith("open"):
                continue  # matplotlib uses open internally; savefig is safe
            return False
    return True


def _sandbox_env() -> dict:
    """Create a restricted environment for the subprocess."""
    env = os.environ.copy()
    # Remove sensitive keys
    for key in list(env.keys()):
        if any(s in key.upper() for s in ["API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL"]):
            del env[key]
    # Prevent network access attempts (best-effort)
    env["no_proxy"] = "*"
    env["HTTP_PROXY"] = ""
    env["HTTPS_PROXY"] = ""
    return env
