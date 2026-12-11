# ADR-0003: Server-Sent Events (not WebSocket) for job progress

- **Status:** Accepted
- **Date:** 2026-12-01
- **Introduced in:** `654e8e6` (feat(studio): runs table API, SSE events, resources endpoint, auto max_jobs); graceful shutdown of streams in `f2100ef` (2026-12-02)
- **Code:** `autoclip_vn/studio/app.py` (`event_stream`, `GET /api/events`, `GET /api/jobs/{id}/events`), `autoclip_vn/studio/static/index.html`

## Context

The Studio UI shows the status, stage and progress of every queued/running job. Before D1 the page polled the
API. Progress is written to SQLite by the per-job runner subprocesses (ADR-0001), not by the web server process, so
the server has no in-memory event bus to push from. The design spec (§5.2, §5.5) asked for progress "via SSE
(instead of polling)" and noted that SSE must authenticate with the login cookie because `EventSource` cannot send
custom headers.

## Options considered

1. **Keep client polling** – one request per tab per interval even when nothing changes; this is what the spec replaced.
2. **WebSocket** – bidirectional, but the browser never needs to send anything on this channel (commands such as
   cancel are normal REST calls), and it needs its own auth and reconnect handling. *Rationale reconstructed from code;
   the spec only names SSE.*
3. **SSE over a plain `StreamingResponse`** – chosen.

## Decision

- `GET /api/events` streams changes for the latest 200 jobs; `GET /api/jobs/{id}/events` streams one job and closes
  when it reaches `done`, `failed` or `canceled`.
- Each stream takes a snapshot of job state from SQLite every 0.5 s (in a worker thread via `asyncio.to_thread`) and
  emits a `data:` event only for jobs whose `{status, stage, progress}` changed. A `: keepalive` comment is sent after
  15 s of silence. Headers disable caching and proxy buffering (`X-Accel-Buffering: no`).
- Auth is the same `httponly`, `samesite=strict` session cookie used by the rest of the API.
- The browser uses `EventSource` and falls back to polling if it is unavailable.
- Streams stop when the server shuts down, so uvicorn can exit without waiting on open connections.

## Trade-offs

- Plain HTTP: works through reverse proxies and tunnels, needs no extra library, and `EventSource` reconnects on its own.
- It is still polling, just moved to the server: every open stream reads the database every 0.5 s. That is cheap for one
  user with a few tabs and would need a shared broadcaster (one poller, many subscribers) for many clients.
- Latency is bounded by the 0.5 s poll interval, not by when the runner writes.
- One-way only; anything interactive stays on REST endpoints.
