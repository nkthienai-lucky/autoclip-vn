# ADR-0001: SQLite in WAL mode with `BEGIN IMMEDIATE` as the job store

- **Status:** Accepted
- **Date:** 2026-12-01 (WAL + `busy_timeout` already in the baseline commit `7d3fd63`)
- **Introduced in:** `7d3fd63`; `BEGIN IMMEDIATE` transaction helper added with server-side drafts in `964d583` (2026-12-03); stricter transactions in `cd0cd23` (2026-12-04)
- **Code:** `autoclip_vn/studio/db.py`, `autoclip_vn/studio/drafts.py`, `autoclip_vn/sched.py`

## Context

AutoClip-VN is a self-hosted, single-user app (laptop, VPS, or a Docker container). Several **processes**
write the same state at the same time:

- the Studio server (FastAPI) creates, cancels and lists jobs;
- every job runs in its own subprocess (`python -m autoclip_vn.studio.runner <id>`) so it can be killed and
  frees VRAM when it exits, and it writes progress, stage runs and results;
- the CLI runs jobs without the server, against the same database (D1 plan, Task 7).

The design spec (`docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md`, §4, §5.5, §10) rejected
separate workers connected through Redis as "too complex for a single user" and chose SQLite with WAL +
`busy_timeout` "because many processes will write".

## Options considered

1. **SQLite, default rollback journal** – readers block writers; the SSE poller and job runners would contend.
   *Rationale reconstructed from code; the spec only states that WAL was turned on because many processes write.*
2. **SQLite in WAL mode, short write transactions taken with `BEGIN IMMEDIATE`** – chosen.
3. **Redis** – rejected in the spec (§4, option C, "separate workers connected through Redis") as too complex
   for a single user. A server database such as PostgreSQL has the same cost (an extra service to install and keep
   running on end-user machines and in the 1-container Docker image); *not discussed in the repo.*

## Decision

- One database file, `data/studio.db`, holds jobs, stage runs, scheduler leases (ADR-0002), drafts/undo history,
  the webhook/automation outboxes, publish queue and AI usage. Each module owns its schema through an
  `ensure_schema()` call made from `db.conn()`; columns are added with idempotent `ALTER TABLE` migrations.
- Connections set `PRAGMA journal_mode=WAL`, `busy_timeout=30000` and `foreign_keys=ON`.
- Any read-compare-write goes through `db.transaction()`, which opens with `BEGIN IMMEDIATE` so the write lock is
  taken *before* the read. Examples: optimistic `rev` checks on drafts (a stale tab gets HTTP 409), atomic
  `queued → running` claims, clip-candidate claims, outbox enqueue in the same transaction as the state change.
- The database file (and its `-wal`/`-shm` files) is set to mode `0600` with `chmod` right after `sqlite3.connect`
  creates it, inside a `0700` data directory.

Tests that exercise this: `tests/test_drafts.py::test_concurrent_processes_only_one_wins`,
`test_concurrent_threads_only_one_wins`, `test_two_tabs_conflict`.

## Trade-offs

- Zero extra services; backup is copying one directory. Works the same in the portable build and Docker.
- All writers are serialised on one lock. That is fine at this scale (`max_jobs` is capped at 8 in
  `studio/worker.py`), but it would not suit many concurrent users.
- WAL needs a local filesystem; `data/` on a network share is not supported.
- Nested transactions are rejected (`RuntimeError`), so callers must pass the open connection down
  (`conn=` parameters) instead of opening a second transaction.
- Revisit if the app becomes multi-user or the job store must be shared between machines.
