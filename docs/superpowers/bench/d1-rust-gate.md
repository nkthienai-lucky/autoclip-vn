# D1 Task 11 — Rust gate for the pitch-panel renderer (2026-12-02)

Decision: **Rust rejected. Multiprocess drawing + per-segment encode adopted in `render_panel`.**

## Method

Real data: `work/Youtube_ayJY9ieBuEU/pitch_full_285.4_32.0.npz` (3201 pitch samples, 32 s window at 285.4 s),
turned into a `PanelData` the same way `concepts/notcao._window_data` does (median_smooth -> sustained_notes ->
voice_stats peak -> grid_range). 960 frames @30 fps, 1080x820, ffmpeg libx264 `-preset fast -crf 14`.
16 cores, 5 runs each, wall seconds. Script: scratchpad `bench.py` (copy kept with the task report); it imports the
worktree package (`PYTHONPATH=.`). Frame draw alone: 3.6-4.1 ms/frame (~3.8 s per 960 frames).

| Variant | median | min | max |
|---|---|---|---|
| (a) sequential Pillow -> one ffmpeg (previous `render_panel`) | 8.08 s | 7.86 | 8.11 |
| (b1) N=8 workers draw, frames streamed in order to ONE ffmpeg (prototype, fork) | 6.51 s | 6.40 | 6.91 |
| (b) N=8 spawn workers, each draws AND encodes its contiguous segment, concat `-c copy` (adopted) | 4.28 s | 4.04 | 5.36 |
| (b-fork) same as (b) with fork workers (not adopted, see below) | 3.42 s | 3.32 | 3.55 |
| (c) pure-encode floor, static frames through the same ffmpeg command | 3.15 s | 3.01 | 3.29 |
| (c') encode floor with the real pre-drawn frames | 3.27-3.39 s | | |

The host is noisy: (a) read 6.95 s in the fork session and 8.08 s in the final session, so compare ratios within a
session. Final session: (b)/(a) = 1.89x. Fork session: 2.03x. Spawn was chosen over fork because the engine runs
stages in threads and fork() in a multi-threaded process (torch/OpenMP/logging locks) can deadlock; spawn costs
~0.8 s of worker start-up (package import). Quality of (b-fork) measured below; spawn draws the same frames.

b1 saturated at ~6 s for every worker count/chunk size tried (3-8 workers, chunks 6/15 frames): the 2.6 GB of raw
frames crossing the pool pipes and the single ffmpeg stdin serialised in the main process. Encoding per segment
removes that transfer. (b) is ~1.9x faster than (a) and ~1.1 s above the floor.

Quality of (b-fork): 960 frames, 32.000 s, identical to (a); decoded PSNR vs (a) 55.4 dB average (min 51.9). Raw drawn
frames are byte-identical (tested). Only GOP/rate-control boundaries differ (+3% file size from the extra IDRs).

## Gate arithmetic

Rust can only shrink the draw part; the best Python variant already sits at the encode floor.

- best_python - floor = 4.28 - 3.15 = **1.13 s** (0.34 s with fork).
- Required: >= 5% of total notcao time. Baseline warm total 58-75 s -> 2.9-3.7 s; cold 214 s -> 10.7 s.
  1.13 s is **1.5-1.9% warm, 0.5% cold**. FAIL (about 3x short warm, 9x cold).
- Required: >= 2x over best Python. Floor/best = 3.15/4.28 -> maximum conceivable speedup **1.36x** (1.11x with fork). FAIL.
- Panel stage baseline weight: `10_ve_panel` 8.1-15.0 s warm (11-26% of total) and 14.8 s cold (6.9%), measured
  contended by the sequential renderer and the parallel `shots_faces`/`lyrics` stages; the uncontended renderer takes ~7 s.

## DAG critical path

`pick_window -> [shots_faces ‖ lyrics -> copy_llm -> subtitles_gfx ‖ panel] -> render`. `panel` depends only on
`pick_window` and runs parallel to `shots_faces` and to the `lyrics -> copy_llm -> subtitles_gfx` chain.

Baseline stage times overlap: panel 8.1-15.0 s warm / 14.8 s cold; shots_faces 13.2-32.3 s warm / 25.5 s cold;
llm 2.4-5.8 s warm / 52.8 s cold. Typical case (cold and the slow warm run): panel finishes before shots_faces and
is off the critical path. Worst case: in the faster warm run panel (15.0 s) and shots_faces (13.2 s) are within
~2 s, so panel can be the last sibling and then sits on the path. It is also on the path whenever the LLM renames
the song/artist and `render_stage` re-renders the panel (`10_ve_panel` again), where the parallel renderer saves
roughly 3-4 s. In neither case can Rust help by more than ~1 s (floor argument above), so the verdict does not depend
on the critical-path question.

Not measured: an end-to-end notcao DAG wall time with 1 vs 8 panel workers. Only the isolated `render_panel`
timings above were taken; under real DAG load the panel workers compete with `shots_faces`/`lyrics` for the same
cores, so the 1.9x isolated gain is an upper bound for the in-DAG gain.

## Decision

- Rust/PyO3 prototype: **not built** (fails the headroom, 5%-of-total and 2x tests; also not on the first-pass critical path).
- Python variant (b) adopted: >= 1.3x (measured 2.03x). Parallel path is the default when cores >= 4 and frames >= 60,
  workers = min(8, cores, `AUTOCLIP_CPU_THREADS` if set); `AUTOCLIP_CPU_THREADS=1` or small jobs use the sequential path.
  Workers are spawned (not forked). Per-segment ffmpeg uses 2 threads each (or cap // workers when capped).
- Revisit Rust only if the encoder moves off x264 (e.g. NVENC) so the encode floor drops below the draw cost.
