# D2 CPU-only optimisation pass (2026-12-02)

Host: 16 logical cores / 23 GB, WSL2, no torch/demucs/CUDA (HPSS vocal fallback + `librosa.pyin` + faster-whisper int8).
Branch `d2-cpu-opt`, baseline = `main` @ d373e59 in a separate worktree (same machine, same session, numba cache warm).
Inputs: `work/Youtube_ayJY9ieBuEU` (536 s), `Youtube_9HUGSN5oB5o`, `Youtube_8YIujFa7ucI` (lyricvideo, Whisper path).
Scripts/raw logs live in the session scratchpad (`cpuopt/`), not in the repo.

**Host caveat that shaped every result.** The 16 logical cores behave like ~8 physical: N busy processes each slow down
1.0x/1.3x/1.7x/2.0x at N=4/8/12/16 (`burn.py`), and the machine carries a background load average of ~4 from other
tenants. Consequences: x264 stops scaling at 8 threads, faster-whisper at 6-8 threads and gets *much* slower at >=12
(75 s at 12 threads, >100 s at 16 vs 27 s at 8), pyin workers stop scaling at 4. Wall times jitter +-15%, so every number
below is from the same session and only large effects are claimed.

## Headline (end-to-end wall, one run each, same input)

| Concept (input) | Before | After | Speed-up | Result check |
|---|---|---|---|---|
| lyricvideo (8YIujFa7ucI, Whisper path) | 96.7 s (first run of session 79.4 s) | 58.3 s | 1.7x (1.4x vs the 79 s run) | qa.ok, LUFS -14.2, 1080x1920; video vs old: PSNR 51.4 dB avg (min 48.5), SSIM 0.997 |
| toppeaks (ayJY9ieBuEU) | 74.8 s | 47.4 s (42.5 s best) | 1.6-1.8x | same 3 peaks: D5@217.82, D5@309.18, A4@419.59 |
| toppeaks (9HUGSN5oB5o) | 47.0 s | 30.2 s | 1.6x | same 3 peaks: G#4@200.58, B3@28.26, A#3@241.32 |
| notcao (ayJY9ieBuEU) | 88.1 s | 51.8 s | 1.7x | -- |
| compare (ayJY + 9HUG) | 70.1 s | 42.4 s | 1.65x | -- |

Both toppeaks outputs have `qa.ok=false` ("1 black segment" at 8.7 s) **before and after**; it is a property of that
source window, not of this work. lyricvideo qa.ok=true, LUFS -14.2.

## Stage table (candidate wins, measured, same input)

| # | Candidate | Stage | Before | After | Kept? |
|---|---|---|---|---|---|
| 1 | Vectorised planar (gbrp, 3xHxW contiguous) frame painter; sin(a+b) expanded so the gradient wave is a 1-D vector | `7_nen_dong` frames only, 1330 frames | 9.0 s (6.8 ms/f) | 2.2 s (1.7 ms/f), max pixel diff 1/255 vs reference | yes |
| 2 | Background intermediate kept at 270x480 yuv444p (crf 10, veryfast); upscaled once in `9_render` (removes the 1080p x264 encode of the bg + its decode) | `render_background` alone | 14.7 s | 2.9 s | yes (BG_VERSION 2) |
|   | ...in the full pipeline (bg runs next to Whisper) | `7_nen_dong` | 38.6-45.5 s | 2.4-3.5 s | yes |
| 3 | Multithreaded HPSS harmonic (`fastdsp.harmonic`: median filters chunked over rows/cols, only harmonic istft); bit-equal (max 1.8e-7) to `librosa.effects.hpss` | `5_tach_giong`, 536 s song | 23.2 s | 6.3 s @4 thr, 4.4 s @8, 3.5 s @15 | yes, lease 4 -> 8 |
|   | ...in pipeline | `5_tach_giong` | 25-27 s | 8.0 s | |
| 4 | Chunked multiprocess pyin (20 s chunks, 2 s overlap, spawn) | `6_do_cao_do`, 536 s | 28.0 s (incl. 3 s numba/import) | 12.9 s @4 workers (2.2x); 8 workers 14.1 s, 15 workers 16.0 s | yes, workers = lease (4) |
|   | quality | | | 18 of 53 606 f0 frames differ (all within 2 s of a chunk edge), 8 voiced flags differ, voiced_prob identical; top-3 peaks unchanged on 2 sources | |
| 5 | Face sampler walks forward with `grab()` instead of one `cap.set` seek (~160 ms) per sample; frame index rule `round(t*fps)` verified identical to POS_MSEC seek | `plan_clips` for a 10 s window | 4.0-5.2 s | 1.9-2.2 s; 4 windows, clips+debug JSON byte-identical | yes |
|   | ...pipeline | `8_cat_canh_tim_mat` (sum of 3 parallel clips) | 38.7-51 s | 15.1 s | |
| 6 | x264 lease 4 -> 8 threads on CPU (`engine.render_res`), 5 each when 3 segment encodes run together | lyricvideo render (44 s 1080x1920) | 17.8 s @4 | 11.7 s @8 (12/15/all: 11.2-11.9) | yes |
|   | ...pipeline | `9_render` | 18.2-20.3 s | 15.5 s | |
| 7 | Whisper CPU lease 4 -> 6 threads (output identical, same 126 words) | `6_loi_bai_hat`, 44 s window | 29-33.7 s | 26.2-27 s (8 thr same as 6) | yes (6, not 8: avoid the cliff above 8) |
| 8 | Background stage lease 4 -> 2 threads (frame gen 1 thread + tiny encode) | scheduling only | | frees 2 threads for Whisper | yes |

Per-concept critical path now (toppeaks ayJY, 42-47 s): HPSS ~8 -> pyin ~13 -> clip ~6 -> segment encodes ~9 -> concat+QA ~2.

## Tested and rejected

| Idea | Measurement | Why rejected |
|---|---|---|
| pyin in threads (ThreadPool chunks) | 150 s audio: serial 8.2 s, 4/8/15 threads 20.5/21.7/22.0 s | `__pyin_helper` is Python-level and holds the GIL; slower than serial |
| More pyin processes than the lease | 8 workers 14.1 s, 15 workers 16.0 s vs 4 workers 12.9 s | ~8 physical cores + 3 s start-up (spawn, scipy import, numba cache load) per worker |
| Lower pyin resolution / fewer thresholds / `yin`+energy voicing | not run | Would change f0 (observation prior and note quantisation) and the task says to keep results close; the helper (4.5 s of 9.1 s per 120 s) is Python-level, so real gains need a rewrite, not a parameter. Left as follow-up |
| Whisper at >8 threads | 12 thr: 75.6 s; 16 thr: >100 s (400% CPU) vs 26.5 s @8 | cliff on this host; capped at 6 |
| x264 above 8 threads | 12 thr 11.67 s, 15 thr 11.87 s, auto 11.17 s | no gain (filters ~1.5 s, audio 1.7 s; encoder is bound by ~8 physical cores) |
| Lower bg resolution to 135x240 / quantised envelope | not run | Frame generation is already 2.2 s (hidden behind Whisper) and the encode is 2.9 s; <1 s possible gain would trade smoothness for nothing |
| Parallel threads for chroma_cqt + mfcc inside `analyze_audio` | warm 3.7 -> 2.8 s, cold first call 7.8 -> 8.7 s (JIT/imports dominate the CLI case) | no win in a fresh process; reverted |
| Encode-preset changes (`veryfast` -> `ultrafast`/`faster`) | not run | Alters size/quality; out of scope for a no-quality-loss pass |
| Rust for any stage | -- | Gate (>=2x vs best Python AND >=5% / critical path) not met: remaining hot spots are x264/ffmpeg or Python-level librosa loops; HPSS got 3.7-6.6x from threading alone |
| Default `single_pass=True` face+scene scan | 10 s window 1.9 s vs legacy 7.4 s | It samples at 0.5 s steps vs the legacy 3/s and is a separate opt-in decision from D1; the forward-grab fix gets most of the gain with byte-identical results |

## Where the remaining time is

* lyricvideo without a subtitle file: Whisper medium int8 beam 5 (26-29 s) is the largest stage and sits on the critical
  path (needs the chosen window). Quality-preserving options are exhausted on this CPU (threads capped at 6-8).
* toppeaks/notcao: pyin (13 s) is serial after HPSS (8 s). Streaming HPSS chunks into pyin would overlap them
  (~6 s) but needs a cache/format change; not attempted.
* Segment/final x264 encodes (3 x ~9 s concurrent, 8 s alone at 4 threads is 3.9 s per segment): CPU-bound at the
  ~8-physical-core ceiling.
* Intermittent 60-150 s stalls were seen at faster-whisper start in 4 of ~12 standalone runs (process at ~3% CPU
  before the model loads: cold page cache for the 1.5 GB model on WSL or a Hugging Face check). Not reproduced on
  demand, so not changed; worth a look with `local_files_only` once a stable repro exists.
* `main` first-run numba/librosa warm-up is ~3 s per fresh process (JIT cache load + scipy imports); every spawned pyin
  worker pays it once.

## Tests added

* `tests/test_fastdsp.py`: HPSS bit-parity (1 and 4 workers); chunked pyin vs serial (voiced_prob exact, <1% f0/voiced differences).
* `tests/test_lyricvideo.py`: fast painter vs reference painter (<= 1 LSB, 40 frames), lowres background size/duration.
* `tests/test_decode.py`: forward-grab `FaceSampler._read_at` equals seek+read for forward, repeated, far and backward targets.
* `tests/test_threads.py`: `render_res` lease widening / splitting.
* Full suite: 335 passed (deselected `tests/test_engine.py::test_notcao_second_run_uses_cache`, env-dependent).
