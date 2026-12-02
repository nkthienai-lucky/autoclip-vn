# D1 — Lõi chạy song song: kế hoạch thực thi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chuyển pipeline autoclip thành đồ thị bước có cache nội dung, lập lịch tài nguyên liên tiến trình (VRAM/CPU/mạng/NVENC) để chạy nhiều job và nhiều bước song song mà không OOM, đo được hiệu quả so với mốc hiện tại.

**Architecture:** Mỗi job vẫn chạy trong tiến trình riêng (huỷ bằng kill). Bên trong job, `Graph` chạy các bước độc lập bằng thread pool; mỗi bước xin **lease** tài nguyên từ bảng SQLite dùng chung (nhiều tiến trình, không cần server). Kết quả bước nằm trong `Store` theo khoá nội dung, ghi nguyên tử (`cachefs`). Server chỉ hiển thị (SSE) và cấp `max_jobs`.

**Tech Stack:** Python 3.12 + uv, SQLite (WAL), `fcntl`, `nvidia-ml-py` (NVML), ffmpeg 8, torch 2.8.0+cu128, FastAPI/SSE; Rust (PyO3/maturin) chỉ qua cổng đo ở Task 11.

**Spec:** `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md` (mục 5, 10b, dự án D1).

## Global Constraints

- Python 3.12 + uv; ffmpeg 8 có NVENC + libass; torch **2.8.0+cu128**; máy đích RTX 5060 8GB, 16 nhân, 23GB RAM; server có thể chỉ CPU.
- VRAM đọc **động qua NVML**, không dùng số cố định; mỗi tiến trình CUDA tính thêm ~300–500MB context vào `gpu_mb`; tiến trình ngoài (Ollama ~7,8GB đã đo) coi là bên chiếm chỗ.
- Artifact ghi **nguyên tử** (file tạm → rename + khoá); không bao giờ "tồn tại là dùng".
- Rust chỉ nhận khi bước chiếm **≥5% tổng thời gian (hoặc đường găng) VÀ nhanh ≥2×** so với phương án Python tốt nhất; luôn giữ bản Python dự phòng + test tương đương.
- Mốc so sánh bắt buộc: kiến trúc **hiện tại** với `max_jobs=1` và `max_jobs=3`; scheduler mới phải thắng cả hai. Mục tiêu: 10 video đồng thời ≥2× mốc `max_jobs=3`; 50 job liên tiếp không OOM; chạy lại có cache ≥5× nhanh hơn lạnh.
- Khoá API chỉ ở `data/settings.json` (600); không đưa ra giao diện/log. Dùng riêng một người; không đa người dùng.
- CLI gọi **cùng engine** với server (không qua HTTP). Bind ngoài localhost luôn đòi mã truy cập (đã có, giữ nguyên).
- Mỗi commit kết thúc bằng dòng `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Test chạy bằng `cd ~/Code/autoclip-vn && .venv/bin/python -m pytest -q`.

## Review Focus

1. **Tiến trình ngoài chiếm VRAM** (Ollama): bước GPU phải rơi về CPU hoặc xếp hàng, không OOM — test ở Task 4.
2. **Job bị SIGTERM/SIGKILL giữa bước:** không để artifact cụt, không để lease/tiến trình mồ côi — Task 3, 4, 7.
3. **Hai job cùng nguồn bắt đầu cùng lúc:** chỉ một lần phân tích, cả hai đều xong — Task 3.
4. **Cùng video nạp lại với tên/đường dẫn khác** (đổi tên, tương đối vs tuyệt đối, ingest hai id) phải cùng vân tay — Task 3.
5. **Server/runner chết khi đang giữ lease:** lease mồ côi được dọn theo pid, hàng đợi không kẹt — Task 4.
6. **4+ job đồng thời trên 16 nhân:** tổng số luồng không vượt ngân sách — Task 5.

---

## File Structure

| File | Trách nhiệm |
|---|---|
| `autoclip_vn/trace.py` (mới) | `Tracer`: ghi giờ/sự kiện từng bước, thay `TIMER`/`ON_STAGE` toàn cục |
| `autoclip_vn/store.py` (mới) | Vân tay nguồn, khoá artifact, `Store.get_or_build`, nhập cache cũ |
| `autoclip_vn/sched.py` (mới) | `Budget`, `LeaseClient` (bảng `leases` SQLite), đọc NVML |
| `autoclip_vn/threads.py` (mới) | Giới hạn luồng cho OpenCV/torch/OMP/ffmpeg/ctranslate2 |
| `autoclip_vn/graph.py` (mới) | `Res`, `Stage`, `Graph.run` (thread pool, phụ thuộc, lease, huỷ) |
| `autoclip_vn/concepts/{chorus,notcao}.py`, `engine.py` (mới) | Đồ thị từng concept + `run_job` dùng chung cho server và CLI |
| `autoclip_vn/bench.py` (mới) | Bộ đo chuẩn: giai đoạn, song song, VRAM từng mô hình |
| `autoclip_vn/analysis/decode.py` (mới) | Một lượt giải mã dùng chung cho cắt cảnh + lấy mẫu mặt |
| `autoclip_vn/studio/{db,worker,runner,app}.py`, `static/index.html` (sửa) | Bảng `runs`, SSE, `/api/resources`, chạy qua engine |
| `autoclip_vn/pipeline.py`, `highnote.py` (sửa) | Bỏ trạng thái toàn cục; chức năng chuyển thành hàm bước |
| `pyproject.toml` (sửa) | Nhóm phụ thuộc cho torch/demucs/torchcrepe/nvidia-ml-py |

---

### Task 1: Mốc cơ sở — commit, phụ thuộc, bộ đo chuẩn

**Files:** Create `autoclip_vn/bench.py`, `tests/test_bench.py`, `docs/superpowers/bench/baseline-2026-12-01.json`. Modify `pyproject.toml`, `autoclip_vn/cli.py`.

**Interfaces:**
- Produces: `bench.run_stage_bench(kind: str, source: str, repeats: int = 3) -> dict` (`{"stages": {name: [seconds…]}, "total": [..]}`); `bench.run_concurrency_bench(kind: str, sources: list[str], max_jobs: int) -> dict` (`{"wall": float, "per_job": [float], "oom": int}`); `bench.measure_models() -> dict` (`{model: {"load_s", "peak_vram_mb", "run_s"}}` cho `demucs`, `crepe_tiny`, `crepe_full`, `whisper_medium`, `yunet`); CLI `autoclip-vn bench {stages|concurrency|models} …` ghi JSON vào `docs/superpowers/bench/`.

- [ ] **Step 1: Commit mốc "trước".** `git add -A` (bỏ qua `data/ work/ out/` đã trong `.gitignore`) → commit `chore: baseline before D1 (Studio MVP + audit fixes)`; `git tag baseline-pre-d1`.
- [ ] **Step 2: Nhóm phụ thuộc.** Trong `pyproject.toml` thêm `[dependency-groups] gpu = [torch==2.8.0, torchaudio==2.8.0, demucs==4.0.1, torchcrepe, dora-search, einops, julius, lameenc, openunmix, pyyaml, tqdm, nvidia-ml-py]` + `[[tool.uv.index]] pytorch-cu128` (explicit) và `[tool.uv.sources]` cho torch/torchaudio. Verify: `uv sync --group gpu --dry-run` không đề nghị gỡ torch; `.venv/bin/python -c "import torch,demucs,torchcrepe,pynvml; print(torch.__version__)"` in `2.8.0+cu128`.
- [ ] **Step 3: Failing test** `tests/test_bench.py::test_stage_bench_aggregates_tracer_timings` (stub chạy giả trả timings `{"a":1.0,"b":2.0}` → `run_stage_bench` trả `stages == {"a":[1.0]*repeats,...}`) và `test_concurrency_bench_counts_oom_markers` (job stub in `CUDA out of memory` → `oom == 1`). Run → FAIL (module chưa có).
- [ ] **Step 4: Implement `bench.py`.** `run_stage_bench` gọi `P.make`/`make_highnote` (bản hiện tại) và đọc `result["timings"]`; `run_concurrency_bench` tạo `max_jobs` tiến trình `autoclip_vn.studio.runner` thật qua DB tạm và đo tường (wall), đếm `OutOfMemoryError` trong log; `measure_models` bọc từng mô hình bằng `pynvml` (`nvmlDeviceGetMemoryInfo` trước/sau, `torch.cuda.max_memory_allocated`). Cấm chạy khi `nvidia-smi` báo VRAM trống <2GB: in cảnh báo và ghi `"gpu_busy": true`.
- [ ] **Step 5: Chạy đo mốc.** `uv run autoclip-vn bench stages notcao work/Youtube_ayJY9ieBuEU/source.mp4 --repeats 3`, `… bench concurrency chorus <3 nguồn cache> --max-jobs 1` và `--max-jobs 3`, `… bench models` → hợp nhất vào `baseline-2026-12-01.json`. Verify: file có đủ 3 phần; nếu GPU đang bị Ollama chiếm thì ghi rõ `gpu_busy` và chạy lại các phép đo GPU sau khi dừng Ollama (hỏi người dùng).
- [ ] **Step 6: Test pass** (`pytest tests/test_bench.py -q`) → commit `feat(bench): baseline benchmark harness and pre-D1 numbers`.

---

### Task 2: `Tracer` thay trạng thái toàn cục

**Files:** Create `autoclip_vn/trace.py`, `tests/test_trace.py`. Modify `autoclip_vn/pipeline.py`, `autoclip_vn/highnote.py`, `autoclip_vn/studio/runner.py`, `autoclip_vn/studio/worker.py`.

**Interfaces:**
- Produces: `class StageEvent(NamedTuple): name: str; status: Literal["start","done","cached","error"]; seconds: float`; `class Tracer: __init__(sink: Callable[[StageEvent], None] | None = None, plan: list[str] | None = None)`; `Tracer.stage(name: str) -> ContextManager[None]`; `Tracer.cached(name: str) -> None`; `Tracer.timings: dict[str, float]`; `Tracer.progress() -> float` (= số bước xong ÷ `len(plan)`, tối đa 0.97); `trace.use(t: Tracer)` (contextvar) và `trace.current() -> Tracer`.

- [ ] **Step 1: Failing tests** (`test_trace.py`): hai thread dùng hai `Tracer` riêng không lẫn timings; `stage()` ném lỗi vẫn phát `status="error"` rồi ném lại; `progress()` với `plan=["a","b","c","d"]` sau khi xong `a,b` bằng 0.5 và không bao giờ vượt 0.97; `cached("x")` tính vào tiến độ nhưng `timings["x"]==0`. Run → FAIL.
- [ ] **Step 2: Implement `trace.py`** (thread-safe, contextvar; không import pipeline).
- [ ] **Step 3: Thay toàn cục.** Trong `pipeline.py`/`highnote.py` xoá `Timer`, `TIMER`, `ON_STAGE`, `global TIMER`; mỗi `TIMER.mark(x)` thành khối `with trace.current().stage("x"):` bao đúng đoạn việc (giữ tên bước cũ để so sánh với mốc). `runner.py` tạo `Tracer(sink=_emit_stage, plan=STAGES[kind])` và `trace.use(...)`; bỏ bảng `TOTAL` và cách suy tiến độ từ số thứ tự tên trong `worker._pump` (đọc `progress` từ sự kiện `@@STAGE`).
- [ ] **Step 4: Verify.** `pytest -q` toàn bộ xanh; chạy `autoclip-vn analyze work/Youtube_9HUGSN5oB5o/source.mp4` vẫn in timings đủ bước.
- [ ] **Step 5: Commit** `refactor: Tracer replaces global TIMER/ON_STAGE`.

---

### Task 3: `Store` — vân tay nguồn và artifact theo khoá nội dung

**Files:** Create `autoclip_vn/store.py`, `tests/test_store.py`. Modify `autoclip_vn/ingest.py` (SourceInfo.id = vân tay), `autoclip_vn/models.py` (`SourceInfo.fp`).

**Interfaces:**
- Consumes: `cachefs.build_once`, `cachefs.locked`.
- Produces: `source_fingerprint(path: Path) -> str` (`"fp_" + 16 hex` của sha1 gồm kích thước + 3 khối 1MiB đầu/giữa/cuối; không phụ thuộc tên/đường dẫn); `class Store: __init__(root: Path)`; `Store.key(stage: str, version: int, **inputs) -> str` (sha1 của JSON chuẩn hoá, số thực làm tròn 2 chữ số); `Store.get_or_build(source_fp: str, stage: str, version: int, inputs: dict, build: Callable[[Path], None], *, filename: str, tracer: Tracer | None = None) -> Path` (đường dẫn `root/<fp>/<stage>/<key>/<filename>`, có `manifest.json` ghi inputs/version/thời gian, gọi `tracer.cached(stage)` khi trúng cache); `import_legacy(work_dir: Path, store: Store) -> int` (nhập `index.json`, `vocals.wav`, `pitch*.npz` bằng hardlink theo "tin tên file", trả số file nhập).

- [ ] **Step 1: Failing tests:**
  - `test_fingerprint_ignores_name_and_relative_path`: cùng nội dung, hai tên/thư mục → bằng nhau; sửa 1 byte ở giữa → khác.
  - `test_key_stable_and_sensitive`: `key("shots",1,start=1.001,end=2)` == `key("shots",1,end=2,start=1.0)`; đổi `version` hoặc một input → khác.
  - `test_get_or_build_runs_once_across_threads_and_processes`: 4 thread + 2 tiến trình gọi cùng khoá, `build` đếm bằng file → đúng 1 lần.
  - `test_killed_build_leaves_no_artifact`: `build` ghi nửa file rồi `os.kill(os.getpid(), SIGKILL)` trong tiến trình con → thư mục đích không chứa file, lần gọi sau dựng lại thành công.
  - `test_import_legacy_counts_files` với thư mục `work/<id>/` mẫu có `index.json`, `vocals.wav`, `pitch_tiny.npz`.
  Run → FAIL.
- [ ] **Step 2: Implement `store.py`.** `manifest.json` ghi **sau** artifact và đóng vai dấu commit; `get_or_build` coi thiếu manifest là chưa có. Dùng `cachefs.locked` trên thư mục khoá chung của khoá artifact.
- [ ] **Step 3: Nối vào ingest.** `ingest()` trả `SourceInfo.fp = source_fingerprint(video)`; thư mục làm việc vẫn `work/<id>` cho tương thích, nhưng cache mới đi qua `Store(work_root/".store")`; khi gặp nguồn hai id cùng `fp` thì dùng chung kho.
- [ ] **Step 4: Verify** `pytest tests/test_store.py -q` xanh; chạy `autoclip-vn analyze` hai lần với `Youtube_ayJY9ieBuEU/source.mp4` và `file_50be2f4eeab2/source.mp4` (cùng video): lần hai in "cached" cho mọi bước.
- [ ] **Step 5: Commit** `feat(store): content-addressed artifact store with fingerprint`.

---

### Task 4: Bộ lập lịch lease liên tiến trình

**Files:** Create `autoclip_vn/sched.py`, `tests/test_sched.py`. Modify `autoclip_vn/studio/db.py` (bảng `leases`, `runs`).

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Res: gpu_mb: int = 0; cpu_threads: int = 1; ram_mb: int = 0; net: int = 0; nvenc: int = 0` (đặt trong `autoclip_vn/res.py` để `graph` và `sched` cùng import); `@dataclass class Budget: gpu_mb: int; cpu_threads: int; ram_mb: int; net: int; nvenc: int`; `read_budget() -> Budget` (VRAM = NVML free − 400MB dự phòng; `cpu_threads` = số nhân − 1; `nvenc` mặc định 3, ghi đè bằng settings; `net` 4; NVML lỗi → `gpu_mb=0`); `class LeaseClient: __init__(db_path: Path, budget: Callable[[], Budget] = read_budget)`; `acquire(res: Res, *, job_id: int | None, stage: str, timeout: float | None = None, cancel: threading.Event | None = None) -> Lease`; `Lease` là context manager có `.release()`; `LeaseClient.reap() -> int` (xoá lease của pid đã chết, trả số lease dọn); `LeaseClient.usage() -> dict`.
- Quy tắc: lease tối đa không vượt ngân sách toàn cục; nếu một yêu cầu **lớn hơn ngân sách tối đa** thì ném `ResourceError` ngay (không chờ vô hạn); FIFO có ưu tiên `job_id` thấp trước; cấp trong một giao dịch `BEGIN IMMEDIATE`.

- [ ] **Step 1: Failing tests:**
  - `test_two_processes_never_exceed_gpu_budget`: ngân sách `gpu_mb=3000`, 4 tiến trình con mỗi cái xin 1500 và giữ 0.3s → ghi lại tổng đang giữ tại mọi thời điểm ≤3000.
  - `test_external_vram_consumer_blocks_gpu_stage`: `budget` giả trả `gpu_mb=300` → `acquire(Res(gpu_mb=2000), timeout=0.2)` ném `TimeoutError`; `acquire(Res(cpu_threads=2))` vẫn cấp.
  - `test_reap_dead_pid_lease`: chèn lease với pid đã chết → `reap()==1` và xin lại được.
  - `test_request_larger_than_budget_fails_fast`: `ResourceError` trong <0.1s.
  - `test_cancel_event_aborts_waiting`: `cancel.set()` khi đang chờ → `acquire` ném `CancelledError` ≤0.3s.
  Run → FAIL.
- [ ] **Step 2: Implement `sched.py` + bảng `leases(id, pid, job_id, stage, gpu_mb, cpu_threads, ram_mb, net, nvenc, created)` và `runs(id, job_id, stage, status, cached, started, finished, seconds)`** trong `db.py` (di trú bằng `CREATE TABLE IF NOT EXISTS`). Chờ bằng vòng ngủ 50ms + `reap()` mỗi giây; không giữ giao dịch khi ngủ.
- [ ] **Step 3: Verify** `pytest tests/test_sched.py -q` xanh (chạy 5 lần liên tiếp để lộ race: `for i in 1 2 3 4 5; do pytest tests/test_sched.py -q || break; done`).
- [ ] **Step 4: Commit** `feat(sched): cross-process lease scheduler with NVML budget`.

---

### Task 5: Giới hạn luồng cho từng thư viện

**Files:** Create `autoclip_vn/threads.py`, `tests/test_threads.py`. Modify `autoclip_vn/analysis/faces.py`, `autoclip_vn/analysis/lyrics.py`, `autoclip_vn/render.py`, `autoclip_vn/highnote.py`, `autoclip_vn/config.py`.

**Interfaces:**
- Produces: `apply_thread_caps(n: int) -> None` (đặt `cv2.setNumThreads(n)`, `torch.set_num_threads(n)` nếu torch có, `OMP/MKL/OPENBLAS_NUM_THREADS`); `ffmpeg_thread_args(n: int) -> list[str]` (`["-threads", str(n), "-filter_threads", str(n), "-filter_complex_threads", str(n)]`); `whisper_cpu_threads(n: int) -> int`.
- Consumes: `Res.cpu_threads` của lease (bước truyền số luồng được cấp xuống đây).

- [ ] **Step 1: Failing tests:** `apply_thread_caps(3)` → `cv2.getNumThreads()==3`; `ffmpeg_thread_args(2)` chứa đủ ba cờ; `config.x264_args()` và NVENC không nhận `-threads` khi `n` không đặt; `faces.FaceSampler` đọc cap hiện hành (kiểm bằng `monkeypatch` cv2).
- [ ] **Step 2: Implement** và nối vào: `FaceSampler`/`detect_shots` (OpenCV), `words_from_whisper` (`WhisperModel(..., cpu_threads=…)`), mọi lệnh ffmpeg trong `render.py`/`highnote.py`/`runner.run_export` (chèn `ffmpeg_thread_args`).
- [ ] **Step 3: Verify** `pytest tests/test_threads.py -q` xanh; chạy `autoclip-vn analyze` với `AUTOCLIP_CPU_THREADS=4` và quan sát `top -H` không vượt ~4 luồng tính toán.
- [ ] **Step 4: Commit** `feat(threads): per-library thread caps driven by lease size`.

---

### Task 6: `Graph` — thực thi đồ thị bước song song

**Files:** Create `autoclip_vn/graph.py`, `tests/test_graph.py`.

**Interfaces:**
- Consumes: `Res`, `LeaseClient.acquire`, `Tracer`, `Store`.
- Produces: `class Ctx: results: dict[str, Any]; opts: Any; store: Store; work: Path; out_dir: Path; cancel: threading.Event; source_fp: str; threads: int`; `@dataclass class Stage: name: str; fn: Callable[[Ctx], Any]; deps: tuple[str, ...] = (); res: Res = Res(); cpu_fallback: Callable[[Ctx], Any] | None = None; cpu_res: Res = Res()`; `class Graph: __init__(stages: list[Stage])` (kiểm tra vòng/trùng tên/dep thiếu); `Graph.run(ctx: Ctx, leases: LeaseClient, tracer: Tracer, max_parallel: int = 4) -> dict[str, Any]`.
- Hành vi: bước chạy khi mọi `deps` xong; xin lease theo `res`; nếu `acquire` hết thời gian chờ GPU và có `cpu_fallback` thì chạy bản CPU với `cpu_res`; một bước lỗi huỷ các bước chưa chạy (kết quả vẫn ném lỗi gốc); `ctx.cancel` dừng nhận bước mới; mỗi bước ghi dòng `runs` qua `db.record_run`.

- [ ] **Step 1: Failing tests (stage giả, `LeaseClient` ngân sách giả):**
  - `test_independent_stages_overlap`: hai bước độc lập ngủ 0.3s mỗi cái → tổng <0.45s; bước phụ thuộc chạy sau cả hai.
  - `test_cycle_and_missing_dep_rejected` (ném `ValueError` lúc dựng).
  - `test_gpu_stage_falls_back_to_cpu_when_vram_busy`: ngân sách `gpu_mb=0` → `cpu_fallback` được gọi, `fn` không.
  - `test_failure_cancels_pending_and_reraises`: bước B lỗi → bước C (phụ thuộc B) không chạy, lỗi gốc ném ra, lease đã trả.
  - `test_cancel_event_stops_new_stages`.
  Run → FAIL.
- [ ] **Step 2: Implement `graph.py`** (`ThreadPoolExecutor(max_parallel)`, hàng đợi sẵn sàng theo bậc phụ thuộc; mọi lease trả trong `finally`).
- [ ] **Step 3: Verify** `pytest tests/test_graph.py -q` xanh.
- [ ] **Step 4: Commit** `feat(graph): resource-aware parallel stage executor`.

---

### Task 7: Đồ thị concept, engine dùng chung, cache theo đoạn

**Files:** Create `autoclip_vn/concepts/__init__.py`, `chorus.py`, `notcao.py`, `autoclip_vn/engine.py`, `tests/test_engine.py`. Modify `autoclip_vn/pipeline.py`, `autoclip_vn/highnote.py` (tách hàm bước, giữ chữ ký công khai `make`/`make_highnote` gọi engine), `autoclip_vn/studio/runner.py`, `autoclip_vn/cli.py`.

**Interfaces:**
- Produces: `engine.run_job(kind: str, source: str, opts: dict, *, job_id: int | None = None, sink: Callable[[StageEvent], None] | None = None, cancel: threading.Event | None = None) -> dict` (cùng khoá kết quả như `P.make`/`make_highnote` hiện tại: `video`, `qa`, `timings`, …); `concepts.chorus.build_graph(opts) -> Graph`, `concepts.notcao.build_graph(opts) -> Graph`.
- DAG: `ingest → [audio_analysis ∥ vocals → pitch_scan] → pick_window → [shots_faces(window) ∥ lyrics(window) ∥ panel(window)] → copy_llm → subtitles_gfx → render → qa` (chorus không có `vocals/pitch/panel`). Khai báo `Res`: `vocals` gpu 2500 (cpu_fallback), `pitch_scan` gpu 900 (cpu_fallback tiny), `lyrics` gpu 2200 hoặc API→`net=1` (cpu_fallback), `shots_faces` `cpu_threads=4`, `panel` `cpu_threads=4`, `copy_llm` `net=1`, `render` `nvenc=1` + `cpu_threads=4`.
- Cache theo khoảng thời gian (qua `Store`): `shots_faces` khoá `(window.start, window.end, content_box, FACE_VERSION)`; `lyrics` khoá `(window, provider, model, SUBS_FINGERPRINT)`.

- [ ] **Step 1: Failing tests (engine với bước giả được monkeypatch):**
  - `test_rerun_with_new_caption_recomputes_only_text_and_render`: chạy `run_job` hai lần, lần hai đổi `card_dark`; kiểm các bước `ingest…shots_faces…lyrics` đều `cached`, chỉ `copy/subtitles_gfx/render/qa` chạy.
  - `test_two_jobs_same_source_analyse_once`: hai `run_job` song song cùng nguồn → bước `audio_analysis` được gọi đúng 1 lần.
  - `test_kill_mid_stage_then_rerun_succeeds`: tiến trình con bị SIGKILL trong `vocals` → lần sau chạy xong, kho không chứa artifact cụt, `leases` rỗng sau `reap()`.
  - `test_result_keys_compatible` so với khoá của kết quả cũ.
  Run → FAIL.
- [ ] **Step 2: Tách hàm bước** từ `pipeline.make`/`make_highnote` thành hàm thuần nhận `Ctx` (không đổi thuật toán; giữ nguyên logic `snap_to_lyrics`, hook, cao độ hai lượt); `make`/`make_highnote` thành lớp mỏng gọi `engine.run_job`.
- [ ] **Step 3: `runner.py` và `cli.py`** gọi `engine.run_job` (CLI dùng `LeaseClient` trên cùng `data/studio.db`, không cần server); runner truyền `cancel` bắt SIGTERM → `cancel.set()` và đợi bước hiện tại tối đa 10s rồi thoát (server kill nếu quá hạn).
- [ ] **Step 4: Verify.** `pytest -q` xanh. Chạy thật: `autoclip-vn make work/Youtube_ayJY9ieBuEU/source.mp4 -n 1` và `autoclip-vn notcao …` cho kết quả tương đương trước (so `qa.json`: `ok`, `duration`, `integrated_lufs` trong ±0.2 LU; so `plan.json` đoạn được chọn **giống hệt** mốc `baseline-pre-d1`).
- [ ] **Step 5: Commit** `feat(engine): concept DAGs with per-window caching, shared by server and CLI`.

---

### Task 8: Một lượt giải mã cho cắt cảnh + lấy mẫu mặt

**Files:** Create `autoclip_vn/analysis/decode.py`, `tests/test_decode.py`. Modify `autoclip_vn/analysis/shots.py`, `autoclip_vn/analysis/faces.py`, `autoclip_vn/pipeline.py` (`plan_clips`).

**Interfaces:**
- Produces: `decode.scan_window(video: Path, start: float, end: float, box: tuple[int,int,int,int] | None, sample_step: float = 0.5) -> ScanResult` với `ScanResult(shots: list[tuple[float,float]], samples: list[tuple[float, list[Face]]])`; `plan_clips` dùng `ScanResult` thay vì mở video 3 lần.
- Mục tiêu đo: bước `shots_faces` nhanh ≥1.5× trên cửa sổ 50s (mốc hiện tại 9–22s) **và** cho cùng kết quả: danh sách shot lệch ≤1 khung; `crop.mode` từng clip giống mốc trên 3 nguồn cache.

- [ ] **Step 1: Failing tests:** `test_scan_matches_legacy_shots_within_one_frame` (so với `detect_shots` cũ trên clip mẫu 20s tổng hợp có 3 cảnh cắt cứng + 1 mờ chuyển); `test_scan_samples_cover_window_at_step`; `test_scan_single_decode_pass` (đếm số lần `VideoCapture` được mở = 1).
- [ ] **Step 2: Implement** đọc tuần tự (`cap.grab()` bỏ khung không cần), tính histogram HSV và chạy YuNet tại các mốc `sample_step` trên chính khung đã giải mã; giữ nguyên `PySceneDetect` làm nguồn thứ hai chỉ khi histogram không tìm thấy cắt (như hiện tại).
- [ ] **Step 3: Verify** `pytest tests/test_decode.py -q`; chạy `autoclip-vn bench stages chorus <nguồn>` và so `shots_faces` với `baseline-2026-12-01.json` (ghi tỉ lệ nhanh hơn vào kết quả); nếu <1.5× thì ghi nguyên nhân vào commit và **không** thay `plan_clips` (giữ bản cũ).
- [ ] **Step 4: Commit** `perf(decode): single decode pass for shots and face sampling`.

---

### Task 9: Server: runs, SSE, `/api/resources`, `max_jobs` tự động

**Files:** Modify `autoclip_vn/studio/{db,worker,runner,app}.py`, `autoclip_vn/studio/static/index.html`, `autoclip_vn/settings.py`. Test: `tests/test_studio_runs.py`.

**Interfaces:**
- Produces: `db.record_run(job_id, stage, status, cached, seconds)`, `db.list_runs(job_id) -> list[dict]`; `GET /api/jobs/{id}/runs`; `GET /api/events` (text/event-stream, mỗi sự kiện `{"job": id, "status": …, "stage": …, "progress": …}`; xác thực bằng cookie như các API khác; gửi `: keepalive` mỗi 15s); `GET /api/resources -> {"budget": Budget, "usage": {...}, "leases": [...]}`; `settings` thêm `max_jobs` cho phép giá trị `0` = tự động (= `min(4, nhân//4)`; trên máy không GPU = `min(2, nhân//8)`).
- UI: thay polling 2s bằng `EventSource('/api/events')` (giữ polling làm dự phòng khi SSE lỗi); thẻ hàng đợi hiện dòng thời gian từng bước (đã cache/đang chạy/xong) và ô "Tài nguyên" (VRAM/luồng đang dùng).

- [ ] **Step 1: Failing tests:** `test_events_stream_requires_auth_and_emits_job_changes` (token đặt → 401 không cookie; có cookie → nhận sự kiện sau khi `db.update`); `test_runs_recorded_per_stage_with_cached_flag`; `test_resources_endpoint_shape`; `test_max_jobs_zero_means_auto`.
- [ ] **Step 2: Implement.** SSE đẩy bằng vòng đọc DB 0.5s (không cần pub/sub liên tiến trình); runner ghi `runs` qua sink của `Tracer`; `worker.max_jobs()` hiểu `0`.
- [ ] **Step 3: Verify.** `pytest -q` xanh; khởi động server, mở giao diện, đẩy 3 job `chorus` → thấy tiến độ cập nhật không trễ >1s và bảng tài nguyên thay đổi; kiểm bằng `curl -N --cookie … localhost:8765/api/events`.
- [ ] **Step 4: Commit** `feat(studio): runs table, SSE events, resources endpoint, auto max_jobs`.

---

### Task 10: Worker GPU thường trú (có điều kiện theo số đo)

**Files:** Create `docs/superpowers/bench/d1-resident-worker-decision.md`; nếu chấp nhận thì thêm `autoclip_vn/gpuworker.py`, `tests/test_gpuworker.py`.

**Interfaces (chỉ nếu chấp nhận):** `GpuWorker.call(model: Literal["demucs","crepe_tiny","crepe_full","whisper_medium"], fn_name: str, **kwargs) -> Any` qua Unix socket trong `data/`; tự thoát sau `idle_s` (mặc định 120) để trả context CUDA; huỷ job = gửi `cancel` rồi kill + dựng lại worker nếu quá 10s.

- [ ] **Step 1: Quyết định bằng số.** Đọc `baseline-2026-12-01.json` (`measure_models`): chấp nhận worker thường trú **chỉ khi** tổng thời gian nạp mô hình mỗi job ≥3s hoặc ≥15% thời gian các bước GPU, **và** tổng `peak_vram_mb` của các mô hình giữ nóng ≤ 60% VRAM trống. Viết kết luận + số liệu vào file quyết định.
- [ ] **Step 2 (nếu không chấp nhận):** commit file quyết định `docs: D1 resident GPU worker rejected (numbers)` và dừng task.
- [ ] **Step 3 (nếu chấp nhận) — failing tests:** `test_worker_reuses_loaded_model_across_calls` (lần 2 nhanh hơn lần 1 ≥50% bằng mô hình giả), `test_cancel_kills_and_respawns`, `test_worker_exits_when_idle`, `test_worker_holds_lease_for_resident_models` (lease `gpu_mb` giữ suốt thời gian sống, nhả khi thoát).
- [ ] **Step 4 (nếu chấp nhận):** implement, nối vào bước `vocals/pitch_scan/lyrics` sau cờ `settings.gpu_worker` (mặc định tắt); verify bằng bench trước/sau; commit `feat(gpuworker): optional resident GPU worker`.

---

### Task 11: Cổng Rust — chỉ làm khi đo đạt ngưỡng

**Files:** Create `docs/superpowers/bench/d1-rust-gate.md`; chỉ khi đạt: `rust/autoclip_core/` (maturin/PyO3), `autoclip_vn/native.py`, `tests/test_native_parity.py`. Modify `autoclip_vn/pitch_panel.py`.

**Interfaces (chỉ khi đạt):** `native.render_panel_frames(data: PanelData, fps: int) -> Iterator[bytes]` (RGB 1080×820) với bản dự phòng Python `pitch_panel.PitchPanel.frame`; `native.available() -> bool`.

- [ ] **Step 1: Đo ba phương án vẽ panel 32s** bằng dữ liệu cao độ **thật** (lấy từ `work/*/pitch_full_*.npz`): (a) hiện tại (tuần tự Pillow + x264 qua pipe), (b) Pillow đa tiến trình chia khung (`min(8, nhân)` tiến trình), (c) prototype Rust PyO3 (`tiny-skia` hoặc `image` + `ab_glyph` với font Be Vietnam Pro). Chạy 5 lần, lấy trung vị; ghi vào `d1-rust-gate.md` cùng tỉ trọng của bước `panel` trong `baseline-2026-12-01.json`.
- [ ] **Step 2: Áp quy tắc cổng.** Rust được nhận khi (c) nhanh ≥2× so với **tốt nhất của (a),(b)** **và** bước `panel` ≥5% tổng thời gian hoặc nằm trên đường găng **sau khi Task 7 đưa panel ra song song**; golden-frame SSIM ≥0.98 so với bản Python trên 5 khung mẫu (kể cả khung có dấu tiếng Việt và khung đỉnh nốt cao). Nếu không đạt → áp dụng (b) nếu nhanh hơn (a) ≥1.3× (đổi trong `render_panel`, test `test_panel_parallel_matches_sequential`), commit `perf(panel): multiprocess frame drawing; Rust rejected (numbers)`, và dừng task.
- [ ] **Step 3 (nếu đạt) — failing test** `tests/test_native_parity.py::test_rust_frame_matches_python_ssim` (SSIM ≥0.98, kích thước 1080×820) và `test_falls_back_to_python_when_unavailable`.
- [ ] **Step 4 (nếu đạt):** implement crate, `native.py` thử import `autoclip_core` và rơi về Python; `Dockerfile` thêm stage build hoặc wheel dựng sẵn (không bắt buộc Rust lúc chạy). Verify: `maturin develop` ghi đè được trong `.venv`; `pytest -q` xanh cả hai chế độ (`AUTOCLIP_NO_NATIVE=1`). Commit `feat(native): Rust panel renderer behind gate`.

---

### Task 12: Dọn dẹp artifact, di trú dữ liệu, nghiệm thu D1

**Files:** Create `autoclip_vn/gc.py`, `tests/test_gc.py`, `docs/superpowers/bench/d1-results.md`. Modify `autoclip_vn/cli.py`, `autoclip_vn/settings.py` (`retention_gb`, `retention_days`), `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md`.

**Interfaces:**
- Produces: `gc.plan(store_root: Path, out_root: Path, max_gb: float, max_days: int) -> list[Path]` (xoá theo LRU, **không** xoá artifact đang được lease hay thuộc job đang chạy); CLI `autoclip-vn gc [--apply]` (mặc định chỉ in kế hoạch); lệnh `autoclip-vn migrate` chạy `store.import_legacy` + gắn `runs` cho job cũ.

- [ ] **Step 1: Failing tests:** `test_gc_never_deletes_leased_or_running_artifacts`; `test_gc_respects_size_budget_lru_order`; `test_gc_default_is_dry_run`; `test_migrate_idempotent` (chạy hai lần: lần hai nhập 0 file).
- [ ] **Step 2: Implement** `gc.py` + CLI + nhóm lệnh `migrate`.
- [ ] **Step 3: Chạy nghiệm thu** và ghi vào `d1-results.md`, mỗi mục kèm số liệu so `baseline-2026-12-01.json`:
  1. Thông lượng 10 video `chorus` đồng thời ≥2× mốc `max_jobs=3` cũ (cùng nguồn cache, cùng máy).
  2. 4 job `notcao` cùng lúc, Ollama **đang** chiếm VRAM: 0 lỗi OOM, bước GPU rơi về CPU hoặc xếp hàng (đọc `runs`/log).
  3. Hai job cùng nguồn: `audio_analysis` chạy 1 lần.
  4. Chạy lại sau khi sửa hook: các bước phân tích đều `cached`; thời gian ≥5× nhanh hơn lần lạnh.
  5. Huỷ job giữa `vocals` (SIGTERM) và SIGKILL runner: không còn tiến trình `autoclip_vn`, `leases` rỗng sau 5s, không có file `.part`/artifact cụt.
  6. 50 job liên tiếp (script bench) không OOM, không rò lease.
  7. Kết quả `qa.json` của 3 nguồn không tệ hơn mốc (`ok`, LUFS ±0.2).
- [ ] **Step 4: Cập nhật spec** mục 7 với số đo thật (giữ nguyên các ngưỡng cũ, ghi đạt/không đạt) và mục 10b (đánh dấu mục đã xử lý); nếu mục tiêu nào **không đạt**, ghi nguyên nhân và đề xuất, không hạ ngưỡng.
- [ ] **Step 5: `pytest -q` toàn bộ xanh** → commit `feat(d1): GC, migration, acceptance results`; `git tag d1-complete`.

---

## Self-review (đã chạy)

- **Phủ spec:** DAG (T7), cache nội dung/nguyên tử/vân tay/nhập cũ (T3), lập lịch VRAM động + CPU + NVENC + net + single-flight (T4, T6), giới hạn luồng (T5), huỷ/thử lại (T6, T7), worker thường trú theo số đo (T10), SSE + resources + `runs` (T9), CLI qua engine (T7), mốc `max_jobs=1/3` + commit mốc + nhóm phụ thuộc (T1), bỏ toàn cục (T2), một lượt giải mã (T8), cổng Rust (T11), GC + migration + nghiệm thu (T12). Chưa có trong D1 (thuộc dự án khác): concept mới, timeline, âm thanh, tìm nguồn, đăng bài.
- **Nhất quán kiểu:** `Res` định nghĩa ở T4 (`autoclip_vn/res.py`) và dùng ở T6, T7; `Tracer`/`StageEvent` (T2) dùng ở T3, T6, T7, T9; `LeaseClient.acquire` chữ ký thống nhất ở T4/T6.
- **Tỉ lệ:** kế hoạch dài khoảng 2,5× spec; mỗi bước nêu chữ ký, giá trị và lệnh kiểm, không chép thân hàm.
