# ADR-0004: Stage graph executor with a content-keyed artifact cache

- **Status:** Accepted
- **Date:** 2026-12-01
- **Introduced in:** `4edc6a9` (content-addressed artifact store), `f5e4e3b` (resource-aware parallel stage executor),
  `4003849` (concept DAGs with per-window caching); chunked render in `1c8946a` (2026-12-03)
- **Code:** `autoclip_vn/graph.py`, `autoclip_vn/store.py`, `autoclip_vn/cachefs.py`, `autoclip_vn/engine.py`, `autoclip_vn/render_chunks.py`

## Context

One video goes through download, beat analysis, vocal separation, pitch tracking, shot/face detection, lyrics
(subtitles or speech-to-text), LLM copywriting, subtitle generation, ffmpeg render and QA. Before D1 this ran as one
sequential function per job. The spec (§2, §5.1, §5.3) set the goals: run independent stages in parallel, reuse
results when the same source or parameters come back, and never leave half-written cache files after a cancel or crash.
It also states that shots, faces and lyrics depend on the chosen time window, so they can only be cached per window.

## Options considered

1. **Sequential pipeline with "file exists = reuse"** (the previous code) – no parallelism, and a killed job could leave
   a truncated file that later runs trusted.
2. **Rewrite the core in Rust** (spec option B) – rejected: weeks of work for little change in per-video time.
3. **An in-repo DAG executor plus a content-keyed store** – chosen (spec option A: "keep Python, add a resource-aware scheduler").

## Decision

- A concept (job type) is a list of `Stage(name, fn, deps, res, cpu_fallback, cpu_res)`. `Graph` validates the graph
  (no cycles, duplicates or missing deps) and runs ready stages on a thread pool. Each stage holds a lease for its
  resources (ADR-0002); a failed stage cancels the stages that have not started, and every stage writes a `runs` row.
- Artifacts live at `<root>/<source fingerprint>/<stage>/<key>/`, where `key` hashes the stage inputs, parameters and
  stage version. The source fingerprint is a SHA-1 of the file size and three 1 MiB blocks, so renaming or re-downloading
  the same file hits the cache.
- Writes are atomic: temp file, then rename, then `manifest.json` as the commit marker, under a cross-process file
  lock. Two jobs on the same source therefore compute a stage once (single-flight); the second waits and reads the result.
- Shots, faces and lyrics are cached per time window. The render is split into chunks of at most 10 s, each keyed only
  by what affects its pixels, and joined with ffmpeg's concat demuxer (`-c copy`).

Measured results (`docs/superpowers/bench/d1-results.md`, `d3-results.md`): after editing the hook text, the analysis
stages were all cache hits (36.87 s → 2.41 s), but total job time only dropped 73.2 s → 43.3 s because the full ffmpeg
re-render took 38.2 s. That miss led to the chunked render in D3, where editing one subtitle line re-encoded only the
chunk containing it, at 14–38 % of the cold render time.

## Trade-offs

- Re-runs and edits are cheap, and two jobs on one source share work.
- Cache keys must include every input that matters; a forgotten parameter or an unbumped stage version means stale
  output. Stage versions (e.g. `FACE_VERSION` in `analysis/faces.py`) are bumped by hand.
- Disk use grows with each variant; `autoclip_vn/gc.py` prunes the store by LRU and refuses to delete when job or
  lease information is missing.
- Threads inside a job, processes across jobs: simple cancel (kill the runner), but Python-level parallelism relies on
  the heavy work releasing the GIL (ffmpeg subprocesses, NumPy, ONNX/torch).
