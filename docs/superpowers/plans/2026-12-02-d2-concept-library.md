# D2 Thư viện concept — Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Biến "concept" thành cơ chế plug-in có đăng ký + form tự sinh, rồi thêm 4 concept: So sánh hai giọng, Top cao trào, Lyric video, Hợp âm.

**Architecture:** Mỗi concept là một module trong `autoclip_vn/concepts/` tự đăng ký một `Concept` (kind, tên hiển thị, đặc tả tuỳ chọn, kế hoạch giai đoạn, `make_opts/build_graph/result`). `engine._concept`, `studio/validate.py`, `studio/runner.py`, CLI và form Studio đều đọc registry thay vì các bảng cứng. Concept mới dùng lại `engine.index_graph`, `Store`, `Graph`, `pitch_panel` và các bước của `notcao/chorus`.

**Tech Stack:** Python 3.12, uv, pytest, pydantic, FastAPI, ffmpeg, torchcrepe, faster-whisper, librosa (đã có từ D1).

**Spec:** `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md` mục 6 (D2) và mục 8 (quyết định: "Hợp âm" đặt cuối D2, xác nhận lại với người dùng trước khi làm).

## Global Constraints

- Mọi bước nặng đi qua `Graph` + `Res` (D1); không tự mở thread/process ngoài cơ chế sẵn có.
- Cache theo `Store` (khoá có version + tham số); không ghi file không nguyên tử; không cache kết quả rỗng do CPU fallback.
- Tên giai đoạn trong `STAGES[kind]` phải khớp đúng tên `Stage.name` để tiến độ đúng.
- Văn bản giao diện/log bằng tiếng Việt; tên kind là ASCII thường (`compare`, `toppeaks`, `lyricvideo`, `chords`).
- Đầu ra 9:16 1080×1920, loudnorm −14 LUFS như concept hiện có; `qa.check` phải ok.
- Nghiệm thu D2: mỗi concept ra video đạt QA trên ≥2 nguồn khác nhau, trong đó ≥1 bài tiếng Việt có phụ đề và ≥1 không có; mỗi concept ≥1 test không cần GPU/mạng (dùng stub trong `tests/engine_stubs.py`).
- Không đổi hành vi 4 kind cũ (`chorus`, `single`, `notcao`, `analyze`): test cũ (267) vẫn pass.

## Review Focus

- Nguồn thứ hai trùng nguồn thứ nhất hoặc không phải cùng bài (compare): báo lỗi rõ, không render rác.
- Nguồn không có giọng hát/ít hơn N đoạn đỉnh (toppeaks): trả ít đoạn hơn và ghi cảnh báo, không crash.
- Bài không có phụ đề và Whisper rỗng (lyricvideo): vẫn ra video (nền động + tiêu đề), cảnh báo "không có lời".
- Option lạ/ngoài whitelist của kind mới bị `validate` từ chối; `source_b` bị kiểm tra như `source` (đuôi file/URL hợp lệ).
- Hai job cùng nguồn khác concept dùng chung cache phân tích (không phân tích lại), kể cả `compare` với hai nguồn đang chạy song song.

---

### Task 1: Registry concept + form tự sinh

**Files:**
- Create: `autoclip_vn/concepts/registry.py`, `tests/test_concept_registry.py`
- Modify: `autoclip_vn/engine.py:337-347` (`_concept`), `autoclip_vn/studio/validate.py` (KINDS, OPTION_SPEC, ALLOWED_BY_KIND), `autoclip_vn/studio/runner.py` (STAGES, ENGINE_KINDS, tiêu đề job), `autoclip_vn/studio/app.py` (endpoint `GET /api/concepts`), `autoclip_vn/cli.py` (lệnh `run`), `autoclip_vn/static/index.html` (form sinh từ `/api/concepts`), `autoclip_vn/concepts/{chorus,notcao,analyze}.py` (đăng ký)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class OptionSpec: name: str; label: str; kind: Literal["num","int","str","bool","enum"]; default: Any; lo: float|None=None; hi: float|None=None; choices: tuple[str,...]=(); help: str=""`
  - `@dataclass(frozen=True) class Concept: kind: str; title: str; stages: tuple[str,...]; options: tuple[OptionSpec,...]; module: str; needs_second_source: bool=False; aliases: tuple[str,...]=()`
  - `register(c: Concept) -> None`, `get(kind: str) -> Concept` (ValueError tiếng Việt nếu lạ), `all_concepts() -> list[Concept]`, `load_all() -> None` (import mọi module concept), `validate_options(kind: str, raw: dict) -> dict` (từ chối khoá lạ, ép kiểu/khoảng theo `OptionSpec`).
  - Module concept phải cung cấp `make_opts(raw)`, `build_graph(opts)`, `result(ctx, tracer) -> dict` (như hiện nay) và hàm tuỳ chọn `job_title(res: dict) -> str`.

- [ ] **Step 1: Viết test** `tests/test_concept_registry.py`: `get("notcao").stages == runner.STAGES["notcao"]` cũ; `validate_options("notcao", {"duration": 30})` ok; `{"nope": 1}` → ValueError; `duration=999` → ValueError; `/api/concepts` trả danh sách có `kind`, `title`, `options[*].name`; `engine._concept("chorus")` và `"single"` cùng module (alias).
- [ ] **Step 2: Chạy test, xác nhận FAIL** — `uv run pytest tests/test_concept_registry.py -q` → ImportError registry.
- [ ] **Step 3: Cài `registry.py`** và đăng ký 4 kind cũ với đúng các tuỳ chọn/khoảng đang có trong `validate.OPTION_SPEC` (chuyển nguyên, không đổi giới hạn). `validate.KINDS/ALLOWED_BY_KIND` suy ra từ registry; giữ nguyên thông điệp lỗi hiện có (test cũ).
- [ ] **Step 4: Nối `engine._concept`, `runner.STAGES/ENGINE_KINDS/tiêu đề`, `app.py /api/concepts`, CLI `autoclip-vn run <kind> <source> [--opt k=v ...]`** (lệnh cũ `make/notcao/analyze` giữ nguyên). `STAGES` vẫn chứa `rerender`, `export` (không phải concept).
- [ ] **Step 5: Form Studio:** `index.html` lấy `/api/concepts`, sinh ô chọn concept + các trường theo `OptionSpec` (num→input number có min/max, enum→select, bool→checkbox, str→text); nếu `needs_second_source` hiện thêm ô "Nguồn thứ hai". Kiểm bằng trình duyệt thật (chụp màn hình), không chỉ test.
- [ ] **Step 6: Chạy toàn bộ test** — `uv run pytest -q` → 267+ pass.
- [ ] **Step 7: Commit** — `feat(d2): concept registry, validate/runner/CLI/form driven by it`.

### Task 2: Concept `compare` — So sánh hai giọng

**Files:**
- Create: `autoclip_vn/concepts/compare.py`, `autoclip_vn/compare_panel.py`, `tests/test_compare.py`
- Modify: `autoclip_vn/studio/validate.py` (tuỳ chọn `source_b` chung), `autoclip_vn/engine.py` (truyền `source_b` vào `Ctx` qua `opts`)

**Interfaces:**
- Consumes: `engine.index_graph()`, `notcao.vocals_stage/pitch_stage` (tách thành hàm dùng lại được `pitch_for(ctx, source) -> tuple[times, midi]`), `analysis.notes.sustained_notes/voice_stats`, `pitch_panel.PanelData/render_panel`.
- Produces: `compare.Opts(source_b: str, duration: float=30, ...)`, `compare_panel.render_compare(a: PanelData, b: PanelData, out: Path, labels: tuple[str,str], fps: int=30) -> Path` (hai đồ thị chồng/đối chiếu cùng trục nốt, màu khác nhau, nốt cao nhất mỗi người hiện nhãn), `compare.result(...)` trả `{"video","highest":{"a":str,"b":str},"window":[t0,t1]}`.

- [ ] **Step 1: Test** (không GPU): với hai `PanelData` giả, `render_compare` ra file mp4 độ dài ≈ `duration`, 1080 rộng; `compare.Opts` với `source_b == source` → ValueError "hai nguồn phải khác nhau"; hai nguồn độ dài chênh >50% đoạn chọn → cảnh báo trong `result["warnings"]`, vẫn ra video.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `compare_panel.render_compare`** (tái dùng `heat`, `PitchPanel` hai lần trên cùng trục: `grid_range` hợp của hai giọng); đoạn so sánh chọn bằng `pick_window` trên giọng A rồi căn B theo tương quan âm thanh (`librosa.sync` hoặc cross-correlation envelope vocal) — ghi độ lệch vào result; nếu tương quan < ngưỡng 0.3 → cảnh báo "hai bản có thể không cùng bài".
- [ ] **Step 4: Cài `compare.py`**: DAG `ingest(A) ∥ ingest(B) → audio_analysis ×2 → vocals ×2 → pitch ×2 → align → pick_window → panel_compare → subtitles_gfx → render → qa`; đăng ký `Concept(kind="compare", needs_second_source=True)`. Hai nhánh A/B chạy song song nhờ `Graph`; cache khoá theo từng nguồn.
- [ ] **Step 5: Chạy test + full suite → PASS.** Kiểm tay bằng 2 bản cover thật, xem video (chụp khung) và ghi số liệu vào `docs/superpowers/bench/d2-results.md`.
- [ ] **Step 6: Commit** — `feat(d2): compare concept (two voices)`.

### Task 3: Concept `toppeaks` — Top cao trào

**Files:**
- Create: `autoclip_vn/concepts/toppeaks.py`, `autoclip_vn/countdown.py`, `tests/test_toppeaks.py`

**Interfaces:**
- Consumes: `notcao` pitch stage, `analysis.notes.sustained_notes/voice_stats`, `engine.plan_clips_cached`, `render` helpers.
- Produces: `toppeaks.Opts(count: int=3 (3..5), clip_seconds: float=8 (4..15), ...)`; `toppeaks.rank_peaks(events: list[NoteEvent], count: int, min_gap: float) -> list[NoteEvent]` (xếp giảm dần theo cao độ rồi độ giữ, loại đỉnh cách nhau < `min_gap` giây); `countdown.card(rank: int, total: int, note: str, w: int, h: int) -> Image` (thẻ số đếm ngược "#3").

- [ ] **Step 1: Test** `rank_peaks`: danh sách NoteEvent giả → đúng thứ tự, không hai đỉnh gần nhau, ít sự kiện hơn `count` → trả đủ những gì có; `Opts(count=9)` → ValueError.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `rank_peaks` + `countdown.card`** (PIL, font từ `FONTS_DIR`).
- [ ] **Step 4: DAG** `ingest → audio_analysis → vocals → pitch → rank_peaks → clips(N song song) → card+gfx → concat đếm ngược #N…#1 → loudnorm → qa`; mỗi clip dùng `plan_clips_cached`; ghép bằng concat copy khi cùng codec. Đăng ký concept.
- [ ] **Step 5: Chạy test + full suite → PASS;** chạy thật trên 2 nguồn, ghi số liệu vào `d2-results.md`.
- [ ] **Step 6: Commit** — `feat(d2): toppeaks concept with countdown`.

### Task 4: Concept `lyricvideo` — Lyric video

**Files:**
- Create: `autoclip_vn/concepts/lyricvideo.py`, `autoclip_vn/beatbg.py`, `tests/test_lyricvideo.py`

**Interfaces:**
- Consumes: `engine.lyrics_res/whisper_cached`, `subtitles.words_to_lines/sentence_groups`, `MediaIndex` (beats từ `audio_analysis`), `highnote.build_ass`.
- Produces: `beatbg.render_background(beats: np.ndarray, duration: float, palette: tuple[str,str], out: Path, fps: int=30) -> Path` (nền động đập theo beat, 1080×1920, ffmpeg filter hoặc PIL pipe); `lyricvideo.Opts(duration: float=45, palette: str="auto", ...)`; lời chạy karaoke theo từ.

- [ ] **Step 1: Test** `render_background` với beats giả → mp4 đúng độ dài/kích thước; `lyricvideo` với lyrics rỗng (stub Whisper trả `[]`) vẫn ra video và `result["warnings"]` chứa "không có lời"; khớp karaoke: thời điểm từ trong ASS = thời điểm từ gốc ±0.05 s.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `beatbg` và DAG** `ingest → audio_analysis → (lyrics ∥ background) → ass karaoke → render(audio gốc) → qa`; chọn đoạn bằng điệp khúc (`select` có sẵn từ chorus). Đăng ký concept.
- [ ] **Step 4: Test + full suite → PASS;** chạy thật 2 nguồn (có/không phụ đề), ghi số liệu.
- [ ] **Step 5: Commit** — `feat(d2): lyric video concept`.

### Task 5: Nghiệm thu D2 + tài liệu (trước "Hợp âm")

**Files:**
- Create: `docs/superpowers/bench/d2-results.md`
- Modify: `README.md` (liệt kê concept), spec mục 6 (đánh dấu D2 tiến độ)

- [ ] **Step 1:** Chạy 3 concept × ≥2 nguồn (≥1 có phụ đề, ≥1 không) qua Studio, ghi QA, LUFS, thời gian, cảnh báo vào `d2-results.md` (trung thực, nêu cả lỗi).
- [ ] **Step 2:** Chạy song song 3 job khác concept cùng nguồn → xác nhận phân tích chỉ chạy một lần (lấy từ trace) và không OOM.
- [ ] **Step 3:** `uv run pytest -q` toàn bộ pass; commit — `docs(d2): acceptance results`.
- [ ] **Step 4: DỪNG và hỏi người dùng** có muốn làm "Hợp âm" không (spec mục 8).

### Task 6 (chỉ sau khi người dùng xác nhận): Concept `chords` — Hợp âm

**Files:**
- Create: `autoclip_vn/analysis/chords.py`, `autoclip_vn/concepts/chords.py`, `tests/test_chords.py`

**Interfaces:**
- Produces: `analysis.chords.detect(wav: Path, hop: float=0.25) -> list[tuple[float, float, str]]` (start, end, nhãn như "Am", "G7"; dùng chroma CQT + mẫu major/minor/7, làm mượt Viterbi; nhãn `"N"` cho đoạn không rõ); `chords.Opts(duration: float=40, ...)`; hiển thị hợp âm hiện tại + 3 hợp âm sắp tới trên timeline.

- [ ] **Step 1: Test** `detect` trên WAV tổng hợp (C–G–Am–F, mỗi hợp âm 2 s) → khớp ≥ 3/4 nhãn đúng; im lặng → `"N"`.
- [ ] **Step 2: Chạy, xác nhận FAIL; cài `detect` và DAG** (dùng stem không-giọng từ Demucs `no_vocals` nếu có, cache theo `Store`). Đăng ký concept.
- [ ] **Step 3: Test + full suite → PASS;** chạy 2 nguồn, ghi `d2-results.md`; commit — `feat(d2): chords concept`.

---

## Self-review

- Phủ spec D2: cơ chế plug-in + form tự sinh (T1), 3 concept (T2–T4), hợp âm cuối + xác nhận (T5–T6), nghiệm thu ≥2 nguồn (T5). Review Focus: nguồn trùng (T2 test), ít đỉnh (T3 test), lời rỗng (T4 test), option lạ (T1 test), cache dùng chung (T5 step 2).
- Chữ ký nhất quán: `Concept/OptionSpec/validate_options` chỉ định nghĩa ở T1, các task sau chỉ dùng.
- Ghi chú: thứ tự T2→T4 độc lập sau T1, có thể giao song song cho các subagent trong worktree riêng (mỗi task chỉ chạm module mới + registry).
