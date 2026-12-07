"""Theo dõi mức dùng & chi phí ước tính LLM / STT / TTS trong SQLite."""

from __future__ import annotations

from contextvars import ContextVar
import sqlite3
import time
from typing import Any

from .webhooks.security import redact_all

job_id_ctx: ContextVar[int | None] = ContextVar("autoclip_job_id", default=None)

USAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  job_id INTEGER,
  purpose TEXT NOT NULL,
  provider TEXT NOT NULL DEFAULT 'custom',
  model TEXT NOT NULL DEFAULT '',
  prompt_tokens INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  audio_seconds REAL NOT NULL DEFAULT 0.0,
  est_cost_usd REAL NOT NULL DEFAULT 0.0,
  free_tier INTEGER NOT NULL DEFAULT 0,
  latency_ms INTEGER NOT NULL DEFAULT 0,
  ok INTEGER NOT NULL DEFAULT 1,
  error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_ai_usage_ts ON ai_usage(ts);
CREATE INDEX IF NOT EXISTS idx_ai_usage_job ON ai_usage(job_id);
"""

# Giá tham chiếu USD trên 1M token (input, output) hoặc mỗi giờ audio cho STT
PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.0),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3-32b": (0.29, 0.59),
}
STT_PRICE_PER_HOUR: dict[str, float] = {
    "whisper-large-v3-turbo": 0.04,
    "whisper-large-v3": 0.111,
    "whisper-1": 0.36,
    "gpt-4o-mini-transcribe": 0.18,
    "gpt-4o-transcribe": 0.36,
}


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(USAGE_SCHEMA)


def detect_provider(base_url: str) -> str:
    u = (base_url or "").strip().lower()
    if "generativelanguage.googleapis.com" in u:
        return "google"
    if "api.groq.com" in u:
        return "groq"
    if "api.openai.com" in u:
        return "openai"
    return "custom"


def estimate_cost(
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    audio_seconds: float = 0.0,
) -> tuple[float, bool]:
    """Trả về (chi phí ước tính USD, có thuộc gói Free Tier hay không)."""
    free_tier = provider in ("groq", "google")
    m = (model or "").strip().lower()
    cost = 0.0
    if audio_seconds > 0:
        rate_hr = STT_PRICE_PER_HOUR.get(m, 0.36 if provider == "openai" else 0.04)
        cost = (float(audio_seconds) / 3600.0) * rate_hr
    elif prompt_tokens or completion_tokens:
        in_p, out_p = PRICING_PER_1M.get(m, (0.20, 0.80))
        cost = (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0
    return (0.0 if free_tier else round(cost, 6)), free_tier


def record_usage(
    purpose: str,
    *,
    base_url: str = "",
    provider: str = "",
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    audio_seconds: float = 0.0,
    latency_ms: int = 0,
    ok: bool = True,
    error: str = "",
    job_id: int | None = None,
) -> None:
    """Ghi 1 bản ghi sử dụng AI; không bao giờ ném ngoại lệ ra ngoài luồng chính."""
    try:
        from .studio import db

        prov = (provider or detect_provider(base_url)).strip() or "custom"
        jid = job_id if job_id is not None else job_id_ctx.get()
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(completion_tokens or 0))
        asec = max(0.0, float(audio_seconds or 0.0))
        est, free = estimate_cost(prov, model, pt, ct, asec)
        safe_err = redact_all(str(error or ""))[:300]
        now = time.time()
        with db._lock:
            c = db.conn()
            c.execute(
                "INSERT INTO ai_usage(ts, job_id, purpose, provider, model, prompt_tokens,"
                " completion_tokens, audio_seconds, est_cost_usd, free_tier, latency_ms, ok, error)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now,
                    jid,
                    str(purpose),
                    prov,
                    str(model or "")[:120],
                    pt,
                    ct,
                    asec,
                    est,
                    1 if free else 0,
                    max(0, int(latency_ms or 0)),
                    1 if ok else 0,
                    safe_err,
                ),
            )
            c.commit()
    except Exception:  # noqa: BLE001
        pass


def summarize_usage(days: int = 30) -> dict[str, Any]:
    from .studio import db

    days = max(1, min(365, int(days)))
    cutoff = time.time() - days * 86400.0
    with db._lock:
        c = db.conn()
        totals = c.execute(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
            " COALESCE(SUM(audio_seconds),0.0) AS audio_seconds,"
            " COALESCE(SUM(est_cost_usd),0.0) AS est_cost_usd,"
            " COALESCE(SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END),0) AS failed_calls"
            " FROM ai_usage WHERE ts >= ?",
            (cutoff,),
        ).fetchone()
        by_prov = c.execute(
            "SELECT provider, model, COUNT(*) AS calls,"
            " COALESCE(SUM(prompt_tokens + completion_tokens),0) AS tokens,"
            " COALESCE(SUM(audio_seconds),0.0) AS audio_seconds,"
            " COALESCE(SUM(est_cost_usd),0.0) AS est_cost_usd,"
            " MAX(free_tier) AS free_tier"
            " FROM ai_usage WHERE ts >= ? GROUP BY provider, model ORDER BY calls DESC",
            (cutoff,),
        ).fetchall()
        by_purp = c.execute(
            "SELECT purpose, COUNT(*) AS calls,"
            " COALESCE(SUM(prompt_tokens + completion_tokens),0) AS tokens,"
            " COALESCE(SUM(audio_seconds),0.0) AS audio_seconds"
            " FROM ai_usage WHERE ts >= ? GROUP BY purpose ORDER BY calls DESC",
            (cutoff,),
        ).fetchall()

    return {
        "days": days,
        "calls": int(totals["calls"]),
        "failed_calls": int(totals["failed_calls"]),
        "prompt_tokens": int(totals["prompt_tokens"]),
        "completion_tokens": int(totals["completion_tokens"]),
        "total_tokens": int(totals["prompt_tokens"]) + int(totals["completion_tokens"]),
        "audio_minutes": round(float(totals["audio_seconds"]) / 60.0, 2),
        "est_cost_usd": round(float(totals["est_cost_usd"]), 4),
        "by_provider": [dict(r) for r in by_prov],
        "by_purpose": [dict(r) for r in by_purp],
    }
