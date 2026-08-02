"""Per-user daily rate limiting for TechResearchAgent.

Backed by a local SQLite database so counters persist across restarts and are
shared by all sessions/workers in the same deployment.

Rules enforced:
    - Quick mode: QUICK_DAILY_LIMIT (default 15) requests per user per day.
    - Deep  mode: DEEP_DAILY_LIMIT  (default 5)  requests per user per day.

The day key uses UTC, so counters reset at 00:00 UTC.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from typing import Dict

import aiosqlite

# ── Module aliasing (tests import both ``tools.rate_limiter`` and
#    ``techresearchagent.tools.rate_limiter``) ─────────────────────────
sys.modules["tools.rate_limiter"] = sys.modules[__name__]
sys.modules["techresearchagent.tools.rate_limiter"] = sys.modules[__name__]

from techresearchagent.config import (
    DEEP_DAILY_LIMIT,
    QUICK_DAILY_LIMIT,
    RATE_LIMIT_DB_PATH,
)


class RateLimitExceededError(Exception):
    """Raised when a user has exhausted their daily quota for a mode."""

    def __init__(self, user_id: str, mode: str, used: int, limit: int):
        self.user_id = user_id
        self.mode = mode
        self.used = used
        self.limit = limit
        super().__init__(
            f"Daily limit reached for {mode} mode: {used}/{limit} requests used."
        )


def _daily_limit(mode: str) -> int:
    return DEEP_DAILY_LIMIT if mode == "deep" else QUICK_DAILY_LIMIT


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


async def _connect() -> aiosqlite.Connection:
    """Open a connection in autocommit mode so we can manage explicit transactions."""
    RATE_LIMIT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = await aiosqlite.connect(str(RATE_LIMIT_DB_PATH), isolation_level=None, timeout=10)
    db.row_factory = aiosqlite.Row
    await db.execute(
        """
        CREATE TABLE IF NOT EXISTS rate_limits (
            user_id TEXT NOT NULL,
            day TEXT NOT NULL,
            mode TEXT NOT NULL,
            used INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, day, mode)
        )
        """
    )
    return db


async def get_usage(user_id: str, mode: str) -> Dict[str, int]:
    """Return ``{used, limit, remaining}`` for the user/mode today (no increment)."""
    db = await _connect()
    try:
        day = _today()
        async with db.execute(
            "SELECT used FROM rate_limits WHERE user_id=? AND day=? AND mode=?",
            (user_id, day, mode),
        ) as cur:
            row = await cur.fetchone()
        used = row["used"] if row else 0
        limit = _daily_limit(mode)
        return {"used": used, "limit": limit, "remaining": max(0, limit - used)}
    finally:
        await db.close()


async def check_and_increment(user_id: str, mode: str) -> Dict[str, int]:
    """Atomically reserve one request for the user/mode today.

    Raises ``RateLimitExceededError`` if the daily quota is already exhausted
    (in which case nothing is incremented).  Returns ``{used, limit, remaining}``
    after incrementing otherwise.
    """
    db = await _connect()
    day = _today()
    limit = _daily_limit(mode)
    try:
        await db.execute("BEGIN IMMEDIATE")
        # Ensure a row exists for today's counter.
        await db.execute(
            "INSERT INTO rate_limits (user_id, day, mode, used) VALUES (?, ?, ?, 0) "
            "ON CONFLICT(user_id, day, mode) DO NOTHING",
            (user_id, day, mode),
        )
        async with db.execute(
            "SELECT used FROM rate_limits WHERE user_id=? AND day=? AND mode=?",
            (user_id, day, mode),
        ) as cur:
            row = await cur.fetchone()
        used = row["used"] if row else 0
        if used >= limit:
            await db.rollback()
            raise RateLimitExceededError(user_id, mode, used, limit)
        await db.execute(
            "UPDATE rate_limits SET used = used + 1 WHERE user_id=? AND day=? AND mode=?",
            (user_id, day, mode),
        )
        await db.commit()
        return {"used": used + 1, "limit": limit, "remaining": max(0, limit - (used + 1))}
    finally:
        await db.close()

