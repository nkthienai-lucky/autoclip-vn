# ADR-0002: Cross-process resource leases stored in SQLite

- **Status:** Accepted
- **Date:** 2026-12-01
- **Introduced in:** `88cef89` (feat(sched): cross-process lease scheduler with NVML budget)
- **Code:** `autoclip_vn/sched.py`, `autoclip_vn/res.py`, used by `autoclip_vn/graph.py` and `autoclip_vn/studio/worker.py`

## Context

A job is a graph of stages (download, vocal separation, pitch, lyrics, render, ...). Some stages need GPU
memory, some need many CPU threads, network slots or NVENC sessions. The target machine in the spec is one
8 GB GPU, 16 cores and 23 GB RAM, and the GPU may already be partly used by other programs (the spec measured an
external process holding ~7.8 GB of 8 GB). Jobs run in separate processes (ADR-0001), and the CLI can run jobs
while the server is up, so an in-process semaphore cannot see the whole machine.

Requirements from the D1 plan (`docs/superpowers/plans/2026-12-01-d1-parallel-core.md`, Task 4): never exceed a
global budget, fail immediately if a request can never fit, FIFO with lower `job_id` first, grant inside one
`BEGIN IMMEDIATE` transaction, and clean up after processes that die while holding resources.

## Options considered

1. **Fixed `max_jobs` only** (the pre-D1 behaviour) – simple, but stages of concurrent jobs could still run out of VRAM.
2. **In-process semaphores** – invisible to other processes (runner subprocesses, CLI). *Rationale reconstructed
   from code.*
3. **A broker (Redis) or a scheduler daemon** – Redis-connected workers were rejected in the spec (§4, option C) as
   too complex for a single user; a separate scheduler daemon is *not discussed in the repo*.
4. **Lease rows in the shared SQLite file** – chosen.

## Decision

- A request is a `Res(gpu_mb, cpu_threads, ram_mb, net, nvenc)`. The budget comes from `read_budget()`: total VRAM read
  through NVML minus memory used outside the leases and a 400 MB reserve (0 when NVML is unavailable), CPU cores
  minus one, RAM minus external usage, 4 network slots and 3 NVENC sessions by default.
- `LeaseClient.acquire()` registers the caller in `lease_waiters`, then in a `BEGIN IMMEDIATE` transaction sums the
  `leases` table, walks the waiters queue in priority order (lower `job_id` first, then FIFO), and inserts a lease only
  if the request fits after the waiters ahead of it. Otherwise it sleeps 50 ms and retries; no transaction is held while
  waiting. Requests larger than the total budget raise `ResourceError` at once. Waiting honours a timeout and a cancel event.
- Leases have no TTL. Each row stores the owner `pid` and process start time; `reap()` deletes rows whose process is dead
  or whose pid was reused. Leases are released in `finally` blocks and via the `Lease` context manager.
- `graph.py` uses this to fall back from GPU to a CPU implementation when VRAM stays unavailable.

D1 acceptance results (`docs/superpowers/bench/d1-results.md`): 4 concurrent jobs with ~6.8 GB of VRAM held by an
external process finished with 0 OOM errors; 50 consecutive jobs finished with 0 leaked leases.

## Trade-offs

- Coordination works across any number of processes with no daemon; the CLI and the server share one budget.
- Polling (50 ms) adds latency and some database traffic while jobs wait.
- Budgets are self-declared per stage (e.g. 2500 MB for Demucs) and only as good as those numbers.
- Liveness-based cleanup only happens when someone calls `reap()`. The D1 results found that an idle server left
  leases of a SIGKILLed runner in place; `f2100ef` (2026-12-02) made the Studio worker loop reap every 5 s, and
  `reset_orphans()` reaps on startup.
- Single machine only: leases are not meaningful across hosts.
