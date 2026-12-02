# D3 Trình chỉnh timeline + nhiều tỉ lệ — Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cho người dùng chỉnh video đã dựng ngay trên web (kéo điểm vào/ra, đổi/thêm/xoá/tách đoạn, sửa sub theo thời gian, hoàn tác/làm lại, lưu bản nháp), xem trước tức thì phần lớp phủ/chữ trên proxy thấp trong trình duyệt, render lại **chỉ các bước/khối bị ảnh hưởng**, xuất 9:16 / 4:5 / 1:1 / 16:9 với bố cục riêng, và chỉnh tay được concept Đo nốt cao.

**Architecture:** (1) Một mô hình chỉnh sửa thuần `editing.py` (kiểm tra + áp lên `EditPlan`) dùng chung cho API, CLI và server-side drafts. (2) `aspects.py` là bảng bố cục duy nhất (hình học, vị trí chữ, kiểu khung) cho Pillow/ASS/ffmpeg và cũng được phát cho trình duyệt. (3) Render lũy tiến: video chia **khối** ≤10 s, mỗi khối khoá theo nội dung (thời gian tương đối, không phụ thuộc vị trí tuyệt đối) qua `Store`; âm thanh dựng riêng một lần; ghép bằng `-c copy` → sửa chữ chỉ encode lại khối chứa chữ. (4) Bản nháp + undo/redo là các snapshot **toàn trạng thái** trong SQLite với khoá lạc quan `rev` (hai tab không ghi đè nhau). (5) Notcao lưu `notcao_edit.json` (chuỗi cao độ, nốt, đỉnh, chữ) để chỉnh và dựng lại panel mà không đo lại. (6) UI vẫn là **một** `index.html` (không build): lõi logic timeline là khối `<script id="timeline-core">` thuần, kiểm bằng node với cùng bộ vector test như Python.

**Tech Stack:** Python 3.12, uv, pytest, pydantic, FastAPI/SQLite (WAL), ffmpeg 8 (libx264 CPU, libass, concat demuxer), Pillow, pysubs2, vanilla JS (không framework), node 22 chỉ để chạy test lõi JS.

**Spec:** `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md` mục 6 (D3), mục 2 (không mục tiêu: không làm Premiere; timeline chỉ chỉnh những gì EditPlan biểu diễn được), mục 7 (D1 đề xuất: giải quyết sàn encode ở D3 bằng proxy/overlay trình duyệt và chỉ encode lại khối bị đổi), mục 8 (kiểm thử).

## Global Constraints

- **CPU trước:** máy dev 16 nhân logic (~8 vật lý), không có thư viện GPU. Mọi tính năng chạy được bằng x264 `veryfast` + numpy/Pillow; không import torch/demucs/torchcrepe trong code mới. Khối video encode **tuần tự** (x264 đã dùng 8 luồng; chạy song song không nhanh hơn).
- **Không hứa < 3 s cho render thật** (render đầy đủ 10–55 s). "Xem trước tức thì" chỉ là lớp phủ/chữ vẽ trong trình duyệt trên proxy 360p (ngân sách: cập nhật khung phủ ≤ 16 ms/khung). Nhãn UI ghi rõ "Xem nhanh (gần đúng)"; render thật là nút riêng.
- Studio giữ **một** `index.html` + FastAPI, không bước build, không CDN. Không thêm file JS/CSS riêng, không `app.mount` static mới.
- Render lại chỉ chạy bước bị ảnh hưởng: khoá `Store` phải chứa **mọi** đầu vào ảnh hưởng điểm ảnh và **không** chứa caption/hashtag/tên file/vị trí tuyệt đối trên timeline (test thuộc tính ở Task 3).
- Artifact ghi nguyên tử (`cachefs`/`Store`); video/plan chỉ bị thay **sau** khi mọi bước thành công (giữ hành vi `_rerender` hiện tại: lỗi → plan.json + video.mp4 cũ còn nguyên).
- Mọi năng lực mới đi qua API (bảng ở từng task) và, nếu hợp lý, CLI (`autoclip-vn edit|export|proxy`, gọi thẳng thư viện, không qua HTTP). Mỗi năng lực có ≥1 test không cần GPU/mạng (ffmpeg `lavfi` tổng hợp ≤ 6 s được phép; có `skipif` khi thiếu ffmpeg như `tests/test_render_e2e.py`).
- Tương thích: payload cũ của `POST /api/projects/{id}/render` (`segments` kiểu vá, `lines` theo chỉ số) và `POST .../export {"ratio"}` vẫn chạy; 5 test rerender trong `tests/test_audit_fixes.py` giữ nguyên **khẳng định** (chỉ đổi stub khi Task 3 đổi nội bộ).
- Khi chạy thử thủ công Studio dùng cổng **8799** và `AUTOCLIP_DATA=$(mktemp -d)`; **không** dùng cổng 8765 hay dữ liệu thật.
- Văn bản UI/log/lỗi tiếng Việt. Mỗi commit kết thúc bằng `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Test: `cd ~/Code/autoclip-vn && .venv/bin/python -m pytest -q` (toàn bộ phải pass sau mỗi task).

## Review Focus (đầu vào dễ làm hỏng nhất → test gán cho task)

1. **Chỉnh làm đoạn rỗng/âm/ngắn/dài, NaN/Inf, 0 đoạn, >8 đoạn, tổng >300 s** → `test_timeline_rejects_degenerate_segments` (T1).
2. **Đoạn chồng nhau:** hai đoạn trùng khoảng nguồn → cảnh báo, vẫn dựng; cue chồng nhau → cắt đuôi cue trước, cue `end<=start` hoặc <0.3 s sau khi cắt → 422 → `test_cues_overlap_trimmed_and_degenerate_rejected` (T1).
3. **Hai tab sửa đồng thời:** `PUT draft` với `expect_rev` cũ → 409 kèm trạng thái hiện tại; undo ở tab A sau khi tab B đã push → 409; hai job `rerender` cùng `out_dir` không chạy chồng → `test_two_tabs_conflict`, `test_undo_stale_rev_conflict` (T4), `test_second_render_waits_for_first` (T5).
4. **Đổi tỉ lệ khi job thiếu artifact** (nguồn đã bị `gc`, `.store` mất, `plan.json`/gfx thiếu, proxy chưa có) → lỗi 409 rõ ràng "nguồn đã bị dọn, hãy tạo lại", không render rác; gfx thiếu thì tự vẽ lại → `test_export_missing_source_is_409`, `test_missing_gfx_is_regenerated`, `test_export_missing_store_rebuilds_chunks` (T5).
5. **Chữ sub khổng lồ:** cue 300 ký tự, một "từ" 300 ký tự không dấu cách, `{\\an9}`/`\N` chèn lệnh ASS, tiêu đề 200 ký tự, dấu tổ hợp → chặn độ dài ở `clean_edits` (T1), thu cỡ chữ + ngắt dòng ≤3 dòng, không tràn khung ở cả 4 tỉ lệ (T2), UI cắt xem trước (T7) → `test_fit_text_*`, `test_ass_injection_neutralised`.
6. **Ranh giới khối:** lệch hình/tiếng, số khung ≠ `round(D·fps)`, nhấp nháy ở mối nối, khối đầu chứa thẻ hook → `test_chunk_seams_frame_exact`, `test_audio_video_duration_within_one_frame` (T3).
7. **Khoá cache sai** (thiếu đầu vào → video cũ; thừa đầu vào → mất cache) → `test_chunk_key_covers_every_pixel_input`, `test_chunk_key_ignores_caption_and_absolute_time` (T3).
8. **Undo sau render/xoá job/xoá dự án;** snapshot quá lớn; lịch sử vô hạn → giới hạn 100 snapshot, mỗi state ≤256 KB → `test_history_cap_and_size_limit`, `test_history_survives_render` (T4).
9. **Notcao:** nốt chồng/ngoài cửa sổ/midi vô lý, đổi đỉnh làm hook còn nhắc nốt cũ, cửa sổ vượt vùng chuỗi cao độ đã lưu → `test_notcao_events_validation`, `test_notcao_peak_change_warns_hook`, `test_notcao_window_outside_series_422` (T6).
10. **Proxy:** nguồn dài, tạo đồng thời hai lần, Range request, đĩa đầy → `test_proxy_single_flight`, `test_proxy_range_206`, `test_proxy_too_long_422` (T5).
11. **Luật client ≠ server** → cùng `tests/data/edit_vectors.json` chạy ở pytest và node (`test_timeline_core_matches_vectors`, T7).
12. **Tương thích ngược** payload cũ + `plan.json` cũ không có `exports.json` → `test_legacy_edits_payload_still_works` (T1), `test_legacy_export_ratio_param` (T5).

---

## File Structure

| File | Trách nhiệm |
|---|---|
| `autoclip_vn/editing.py` (mới) | `apply_edits`, `normalize_cues`, `plan_to_doc`; hằng giới hạn; không I/O |
| `autoclip_vn/aspects.py` (mới) | Bảng `Aspect` 4 tỉ lệ, `plan_for`, `resolve_layout`, `to_public` |
| `autoclip_vn/render_chunks.py` (mới) | `plan_chunks`, `clips_in_span`, khoá khối, `render_incremental`, dựng âm thanh, ghép |
| `autoclip_vn/proxy.py` (mới) | `build_proxy`, `proxy_for` (Store, single-flight) |
| `autoclip_vn/notcao_edit.py` (mới) | `NotcaoEdit` (pydantic), `save/load`, `apply_notcao_edits`, `rerender_notcao` |
| `autoclip_vn/studio/drafts.py` (mới) | Snapshot, undo/redo, khoá lạc quan, bản nháp đặt tên |
| `autoclip_vn/studio/validate.py` (sửa) | `clean_edits` thêm `timeline`, `cues`; `clean_notcao_edits` |
| `autoclip_vn/{overlay,subtitles,render,pipeline}.py` (sửa) | Tham số `aspect`, `span`, `fit_text`; `_rerender` gọi `editing` + `render_chunks` |
| `autoclip_vn/concepts/notcao.py` (sửa) | Ghi `notcao_edit.json`; tách `compose()` dùng lại |
| `autoclip_vn/studio/{db,app,runner}.py` (sửa) | Bảng `edit_log/edit_head/drafts`, endpoint mới, job `proxy`, `export` theo aspect |
| `autoclip_vn/studio/static/index.html` (sửa) | Trình chỉnh timeline, xem nhanh trên proxy, nháp/undo, tỉ lệ, form Notcao |
| `autoclip_vn/cli.py`, `bench.py` (sửa) | `edit`, `export`, `proxy`; `bench d3` |
| `tests/{test_editing,test_aspects,test_render_chunks,test_drafts,test_proxy_export,test_notcao_edit,test_timeline_js}.py`, `tests/data/edit_vectors.json` (mới) | Test theo task |

---

### Task 1: Mô hình chỉnh sửa thuần (timeline + cue) và kiểm tra dữ liệu

**Files:** Create `autoclip_vn/editing.py`, `tests/test_editing.py`, `tests/data/edit_vectors.json`. Modify `autoclip_vn/studio/validate.py` (`clean_edits`), `autoclip_vn/pipeline.py` (`_rerender` gọi `editing.apply_edits`).

**Interfaces:**
- Produces:
  - Hằng: `MIN_SEG_S=3.0, MAX_SEG_S=120.0, MAX_SEGS=8, MAX_TOTAL_S=300.0, MIN_CUE_S=0.3, MAX_CUES=500, MAX_CUE_CHARS=300`.
  - `class EditError(ValueError)`.
  - `@dataclass class Applied: plan: EditPlan; changed: list[str]; warnings: list[str]` (`changed` = id đoạn có cửa sổ nguồn đổi hoặc mới).
  - `apply_edits(plan: EditPlan, edits: dict, *, src_dur: float, replan: Callable[[Window, float, str], list[Clip]], regen_words: Callable[[Window], list[Word]]) -> Applied` — thuần: `replan(window, offset, prefix)` và `regen_words(window)` do người gọi tiêm (rerender thật tiêm bản có cache `Store`; test tiêm giả).
  - `normalize_cues(cues: list[dict], total: float) -> tuple[list[LyricLine], list[str]]`.
  - `plan_to_doc(plan: EditPlan) -> dict` (trạng thái đầy đủ: `{"timeline":[{id,start,end,title,subtitle}], "cues":[{start,end,text}], "hook":{dark,highlight}, "brand":{name,tagline,collection}, "layout", "caption", "hashtags"}`; cùng định dạng mà `clean_edits` nhận lại → vòng tròn không mất thông tin).
- Khoá `edits` mới trong `clean_edits`: `timeline` (danh sách **có thứ tự** thay thế toàn bộ đoạn; `id` là id sẵn có hoặc `new:<1-16 ký tự \w>`; bắt buộc `start,end`; ≤8) và `cues` (thay toàn bộ lời; ≤500; `text` ≤300 ký tự, bỏ `\x00`; `start,end` số hữu hạn 0..300). `timeline` loại trừ `segments`, `cues` loại trừ `lines` (cùng gửi → ValueError "không dùng cùng lúc").

- [ ] **Step 1: Vector test dùng chung** `tests/data/edit_vectors.json` (JSON thuần, dùng lại ở Task 7 cho JS): mỗi phần tử `{name, plan: {segments:[[start,end]], duration_src}, op: {...}, expect: {ok: bool, segments?: [[s,e]], cues?: [[s,e,text]], error?: "chuỗi con của thông báo"}}`; phủ: trim vào/ra, tách, xoá, thêm, đổi thứ tự, kéo cue, resize cue, cue chồng, cue ngoài tổng độ dài, đoạn <3 s, >120 s, tổng >300 s, 9 đoạn, đoạn kết thúc sau độ dài nguồn.
- [ ] **Step 2: Failing tests** `tests/test_editing.py` (không cần ffmpeg): `test_timeline_rejects_degenerate_segments` (parametrize: `end<=start`, `start<0`, `NaN`, `inf`, độ dài 2.9 s, 120.1 s, 0 đoạn, 9 đoạn, tổng 301 s, `end>src_dur+0.05` → ValueError chứa đúng cụm "độ dài phải từ 3 đến 120 giây"/"ngoài độ dài nguồn"/…); `test_timeline_reorder_add_remove` (đổi thứ tự → `Segment.start` liên tục, `EditPlan` validate lại ok; đoạn mới gọi `replan` đúng 1 lần với `offset` = tổng độ dài các đoạn trước, `prefix="<id>c"`; đoạn không đổi **không** gọi `replan`); `test_overlapping_source_windows_warn` (hai đoạn trùng nguồn → `warnings` 1 phần tử, vẫn ok); `test_cues_overlap_trimmed_and_degenerate_rejected` (cue A 1–4 và B 3–6 → A cắt còn 1–3 + cảnh báo; cue `end<=start` → EditError; cue còn <0.3 s sau khi cắt → EditError; cue vượt `plan.duration` → cắt `end`, cue bắt đầu ≥ `duration` → EditError); `test_cue_text_cap_and_nul` (301 ký tự → ValueError ở `clean_edits`; `\x00` → ValueError); `test_exclusive_keys` (`timeline`+`segments`, `cues`+`lines` → ValueError); `test_doc_roundtrip` (`plan_to_doc` → `clean_edits` → `apply_edits` ra plan tương đương, không gọi `replan`); `test_legacy_edits_payload_still_works` (payload `segments`/`lines` cũ cho kết quả y hệt trước refactor — dùng chính các case của `test_audit_fixes.py` 297–371).
- [ ] **Step 3: Chạy, xác nhận FAIL** (`ModuleNotFoundError: autoclip_vn.editing`).
- [ ] **Step 4: Cài `editing.py`** bằng cách **chuyển nguyên** logic `_rerender` đoạn "áp chỉnh sửa" (hook/brand/layout/caption/hashtags/lines/segments/dời lời/`hook_card.end` tính lại) sang `apply_edits`, thêm nhánh `timeline` và `cues`. Thuật toán `normalize_cues`: sắp theo `start` (ổn định) → với mỗi cặp liền kề nếu `a.end > b.start` thì `a.end = b.start` và ghi cảnh báo; sau đó loại/ném lỗi theo `MIN_CUE_S`; `end` kẹp về `total`. `_rerender` giữ nguyên chữ ký, đọc `plan.json`, tiêm `replan=lambda w,off,pfx: plan_clips(...)[0]` và `regen_words` hiện có.
- [ ] **Step 5: Chạy** `pytest tests/test_editing.py tests/test_audit_fixes.py -q` → PASS; toàn bộ `pytest -q` → PASS.
- [ ] **Step 6: Commit** — `feat(d3): pure edit model (timeline, cues) shared by API/CLI/drafts`.

---

### Task 2: Bố cục riêng cho 4 tỉ lệ (aspects)

**Files:** Create `autoclip_vn/aspects.py`, `tests/test_aspects.py`. Modify `autoclip_vn/overlay.py` (`frame_overlay`, `stack_mask`, `hook_card` đặt vị trí), `autoclip_vn/subtitles.py` (`build_ass`, `write_ass`, `fit_text`), `autoclip_vn/render.py` (`build_command`, `_clip_filter`, `Graphics`).

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Rect: x:int; y:int; w:int; h:int`
  - `@dataclass(frozen=True) class NotcaoGeom: video: Rect; panel: Rect; panel_scale: float; bg: tuple[int,int,int]` (dùng ở Task 6).
  - `@dataclass(frozen=True) class Aspect: ratio:str; w:int; h:int; layouts:tuple[str,...]; video_h:int; title_y:dict[str,int]; lyric_y:dict[str,int]; title_align:Literal["center","left"]; title_fs:int; sub_fs:int; lyric_fs:int; margin_x:int; card_y:int; card_w:int; card_x:Literal["center","left"]; frame_style:Literal["full","compact"]; notcao:NotcaoGeom`
  - `RATIOS=("9:16","4:5","1:1","16:9")`, `ASPECTS: dict[str, Aspect]`, `get(ratio:str)->Aspect` (ValueError "tỉ lệ phải thuộc …"), `for_size(w:int,h:int)->Aspect` (kích thước lạ → 9:16 để tương thích), `resolve_layout(a:Aspect, layout:str)->str` (4:5 và 9:16 hỗ trợ `fill|stack`; 1:1 và 16:9 chỉ `fill`, `stack`→`fill`), `plan_for(plan:EditPlan, ratio:str)->EditPlan` (bản sao với `width/height/layout` theo tỉ lệ, không ghi đĩa), `to_public()->list[dict]` (JSON cho trình duyệt: cùng số liệu → UI không nhân đôi hằng).
  - `subtitles.fit_text(text:str, font_path:Path, max_w:int, base_fs:int, *, max_lines:int=3, min_fs:int=26) -> tuple[int,str]` (cỡ chữ + chuỗi đã ngắt dòng bằng `\N`; thu cỡ trước, rồi ngắt theo từ, từ dài hơn `max_w` bị cắt cứng theo ký tự; luôn ≤ `max_lines` dòng, thêm "…" khi buộc phải cắt).
  - `overlay.frame_overlay(brand, out, aspect: Aspect|None=None)`; `overlay.stack_mask(out, h=1020, solid=730, *, aspect: Aspect|None=None)`; `subtitles.build_ass(plan, aspect: Aspect|None=None)`, `write_ass(plan, path, aspect=None)`; `render.build_command(..., aspect: Aspect|None=None)`. `aspect=None` ⇒ `for_size(plan.width, plan.height)`; 9:16 phải cho **kết quả byte-giống bản hiện tại** (golden).
- Bảng giá trị khởi đầu (chỉnh bằng mắt ở Task 8, ghi vào `d3-results.md`; **thay đổi chỉ được làm trong `aspects.py`**):

| ratio | w×h | layouts | video_h (stack) | title_y fill/stack | lyric_y fill/stack | card_y · card_w · card_x | frame |
|---|---|---|---|---|---|---|---|
| 9:16 | 1080×1920 | fill, stack | 1020 | 1250 / 1300 | 835 / 905 | 1300 · 744 · center | full (hiện có) |
| 4:5 | 1080×1350 | fill, stack | 716 | 880 / 914 | 587 / 636 | 914 · 744 · center | compact |
| 1:1 | 1080×1080 | fill | — | 700 | 930 | 560 · 860 · center | compact |
| 16:9 | 1920×1080 | fill | — | 900 (căn trái, `margin_x=96`) | 1000 | 540 · 900 · left | compact |

  `compact` = khung mới: dải tối mép trên, logo + tên kênh nhỏ góc trên trái, tagline, `COLLECTION #n` góc trên phải; **không** hoạ tiết ở giữa/viền phải (không che nội dung). Notcao (Task 6): 4:5 video 1080×530 + panel 1080×820; 1:1 video 1080×424 + panel ×0.8 (864×656, căn giữa, bg `(11,11,22)`); 16:9 video 1080×1080 (trái) + panel ×0.7778 (840×638, căn giữa dọc); 9:16 như hiện tại (video 1080×1100 + panel 1080×820).

- [ ] **Step 1: Failing tests** `tests/test_aspects.py`: `test_ratios_complete_and_get_errors`; `test_notcao_rects_tile_frame` (với mỗi tỉ lệ: `video`/`panel` nằm trong khung, không chồng nhau, `panel_scale` đồng nhất cả hai chiều); `test_layout_resolution` (`stack` ở 1:1/16:9 → `fill`); `test_9x16_unchanged_golden` (`write_ass`, `build_command`, `frame_overlay` ở 9:16 giống snapshot `tests/data/golden_9x16_*` ghi từ **trước** khi sửa — tạo snapshot ở Step 2 bằng code cũ); `test_ass_positions_inside_frame` (mỗi tỉ lệ × layout: mọi `\pos`/margin trong `[0,w]×[0,h]`, `title_y < lyric_y` không xảy ra ngược ở 9:16/4:5 và không chồng chữ ở 1:1/16:9: khoảng cách ≥ `sub_fs`); `test_fit_text_*` (300 ký tự → ≤3 dòng, cỡ ≥`min_fs`, độ rộng đo bằng `ImageFont.getlength` ≤ `max_w`; một từ 300 ký tự liền → bị cắt + "…"; chuỗi chứa `{\an9}`/`\N` được `_esc` vô hiệu hoá: ASS xuất ra không chứa `{\` từ nội dung người dùng — `test_ass_injection_neutralised`); `test_compact_frame_does_not_cover_content` (ảnh `frame_overlay` 16:9/1:1/4:5: ≥95% pixel của vùng giữa 60% có alpha=0); `test_render_each_aspect_dimensions` (ffmpeg `lavfi` testsrc2 1280×720 6 s → `render(plan_for(plan, r), …)` → `qa.check` width/height đúng `Aspect.w/h` cho 4 tỉ lệ; khung `ffmpeg -vf select` không toàn đen).
- [ ] **Step 2: Chụp snapshot 9:16 bằng mã hiện tại** vào `tests/data/golden_9x16_*`, rồi chạy test → FAIL.
- [ ] **Step 3: Cài `aspects.py`** + tham số hoá `overlay/subtitles/render` (`STACK_H`, `CARD_CENTER_Y`, `LAYOUT_Y` giữ làm giá trị 9:16 mặc định). `build_ass`: dùng `title_align` (`\an8` giữa hoặc `\an7` trái với `\pos(margin_x, y)`), `fit_text` cho tiêu đề/phụ đề/lời, kích cỡ theo `Aspect`. `_clip_filter` stack dùng `aspect.video_h`; thẻ hook dùng `card_x` (`x=(W-w)/2` hoặc `x=margin`).
- [ ] **Step 4: Chạy** `pytest tests/test_aspects.py tests/test_render_e2e.py -q` → PASS; `pytest -q` toàn bộ.
- [ ] **Step 5: Commit** — `feat(d3): per-aspect layouts (9:16, 4:5, 1:1, 16:9) and text fitting`.

---

### Task 3: Render lũy tiến theo khối + cache khoá nội dung

**Files:** Create `autoclip_vn/render_chunks.py`, `tests/test_render_chunks.py`. Modify `autoclip_vn/render.py` (`build_command(..., span: tuple[float,float]|None=None, with_audio: bool=True)`, tách `build_audio_command`), `autoclip_vn/subtitles.py` (`build_ass(plan, aspect, span=None)`: cắt + dời sự kiện về gốc `span`, bỏ `\fad` vào khi sự kiện bắt đầu trước `span`), `autoclip_vn/pipeline.py` (`_rerender` dùng `render_incremental`, `STAGES["rerender"]` đổi tên bước), `autoclip_vn/studio/runner.py` (`STAGES["rerender"]`), `tests/test_audit_fixes.py` (đổi stub `render` → stub `render_chunks.render_incremental`, giữ nguyên khẳng định).

**Interfaces:**
- Produces (trong `render_chunks.py`):
  - `RENDER_VERSION: int = 1`, `CHUNK_MAX_S: float = 10.0`.
  - `@dataclass(frozen=True) class Chunk: index:int; t0:float; t1:float; frames:int`.
  - `plan_chunks(plan: EditPlan, max_s: float = CHUNK_MAX_S) -> list[Chunk]` — ranh giới đặt tại: đầu mỗi đoạn, `hook_card.end` (làm tròn về khung), rồi chia đều mọi khoảng > `max_s`; **mọi ranh giới là bội của `1/fps`**; tổng `frames == round(plan.duration*fps)` (khối cuối nhận phần dư); `max_s<=0` ⇒ đúng 1 khối (đường lùi).
  - `clips_in_span(plan: EditPlan, t0: float, t1: float) -> list[Clip]` — clip cắt theo `[t0,t1)`, `start` tương đối `t0`, `src_in` dịch theo phần cắt đầu, `crop.keys` dịch bằng `shift_crop_keys`.
  - `shift_crop_keys(keys: list[tuple[float,float]], delta: float) -> list[tuple[float,float]]` (bỏ khoá `t<delta` nhưng giữ khoá gần nhất trước đó đặt ở `t=0`).
  - `chunk_inputs(plan, chunk: Chunk, aspect: Aspect, ass_text: str, gfx_hash: dict[str,str], source_fp: str, encoder: str) -> dict` (đầu vào cho `Store`: JSON chuẩn hoá của `clips_in_span`, `ass_text` đã cắt, băm gfx dùng trong khối, `layout`, `ratio`, `content_box`, `fps`, `encoder`, `source_fp`, `RENDER_VERSION`; **không** có `chunk.index`, `t0`, `caption`, `hashtags`).
  - `audio_inputs(plan: EditPlan, source_fp: str) -> dict` (danh sách cửa sổ nguồn + `loudness_lufs` + phiên bản).
  - `@dataclass class RenderReport: video: Path; chunks: list[dict]  # {index,key,cached,seconds}; audio_cached: bool; encoder: str`
  - `render_incremental(plan: EditPlan, src_w: int, src_h: int, out: Path, *, store: Store, source_fp: str, gfx_dir: Path, ratio: str = "9:16", tracer: Tracer | None = None, max_s: float = CHUNK_MAX_S) -> RenderReport` — `gfx_dir` chứa `frame.png/hook_card.png/mask.png`; thiếu → tự vẽ lại (Task 5 test). Gọi `tracer.stage("3_khoi_video"|"4_am_thanh"|"5_ghep")`, `tracer.cached(...)` khi toàn bộ trúng cache.
  - `store_for(plan: EditPlan) -> tuple[Store, str]` — `Store(<thư mục cha của thư mục chứa source_path>/.store)` và `source_fingerprint(source_path)`; nguồn không còn → `EditError("Nguồn đã bị dọn (gc); hãy tạo lại video từ nguồn")`.
- Thuật toán khối (không tầm thường, viết đúng chỗ này): mỗi khối encode thành `.ts` (H.264, GOP đóng `-x264-params open-gop=0`, `-bf 2` cho phép, `-g=fps*2`, `-frames:v chunk.frames`, `-an`) → `Store.get_or_build(stage="vchunk")`; âm thanh dựng **một lần** (`-vn`, concat các đoạn như `build_command` cũ, `loudnorm` một lượt, AAC) → `Store stage="audio"`; ghép: `ffmpeg -f concat -safe 0 -i list.txt -i audio.m4a -map 0:v -map 1:a -c copy -shortest -movflags +faststart` (vài giây, không encode). Encoder lấy từ `config.video_encoder_args()` và đưa vào khoá; nếu NVENC lỗi giữa chừng → bỏ cache khối của lần này và encode **tất cả** khối bằng x264 (không trộn encoder trong một video).

- [ ] **Step 1: Failing tests** `tests/test_render_chunks.py`:
  - Thuần (không ffmpeg): `test_plan_chunks_frame_aligned` (mọi `t0*fps` nguyên; tổng frames = `round(D*fps)`; khối đầu kết thúc đúng tại `hook_card.end` làm tròn; `max_s=0` → 1 khối); `test_clips_in_span_cuts_and_shifts_keys`; `test_chunk_key_covers_every_pixel_input` (đột biến từng trường: `crop.cx`, `crop.keys`, `src_in`, `layout`, `ratio`, `ass_text`, hash `hook_card.png`, `content_box`, `encoder`, `source_fp`, `RENDER_VERSION` → khoá **đổi**); `test_chunk_key_ignores_caption_and_absolute_time` (đổi `caption`/`hashtags`, hoặc chèn một đoạn ngắn trước đó làm mọi khối dời 3 s → khoá các khối sau **giữ nguyên**).
  - Với stub encoder (đếm số lần gọi `ffmpeg` qua `monkeypatch` `media.run`): `test_caption_only_edit_encodes_nothing` (render, sửa caption, render lại → 0 khối encode, 0 âm thanh, chỉ ghép); `test_lyric_edit_encodes_only_overlapping_chunks`; `test_hook_edit_encodes_only_head_chunk`; `test_trim_segment_reuses_later_chunks` (rút đoạn 1 đi 2 s → các khối của đoạn 2 trúng cache dù lệch vị trí tuyệt đối, chỉ khối chứa chỗ cắt + âm thanh được dựng lại); `test_undo_edit_hits_cache` (sửa rồi hoàn về → 0 encode).
  - Với ffmpeg thật (`lavfi`, nguồn 1280×720 20 s, plan 2 đoạn ~12 s): `test_chunk_seams_frame_exact` (`ffprobe -count_frames` = `round(D*fps)`, PTS tăng đơn điệu, `ffmpeg -v error -f null` không lỗi; khung ở mối nối không khác khung của bản 1 khối quá ngưỡng PSNR ≥ 35 dB); `test_audio_video_duration_within_one_frame` (|dur video − dur audio| ≤ 1/fps + 1 ms); `test_single_chunk_fallback_equivalent` (`max_s=0` cho cùng số khung/kích thước).
  - Chạy lại cũ: 5 test rerender trong `tests/test_audit_fixes.py` vẫn pass sau khi đổi stub.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `render_chunks.py`** + tách `build_audio_command` + `span` cho `build_command/build_ass`; nối `_rerender`: sau `apply_edits` → `2_do_hoa_sub` (PNG vào `gfx_dir`, băm nội dung) → `render_incremental` → thay `plan.json`/`video.mp4` nguyên tử → cover → QA. Tên bước mới `STAGES["rerender"] = ["1_ap_chinh_sua","2_do_hoa_sub","3_khoi_video","4_am_thanh","5_ghep","6_qa"]`. `replan`/`regen_words` đi qua `Store` theo cửa sổ (`plan_clips_cached`-tương đương dùng `store_for`; khoá `shots_faces`/`lyrics` như engine) → kéo lại điểm vào/ra cũ không tính lại cắt cảnh/mặt/lời.
- [ ] **Step 4: Cổng đo trên video thật** (CPU): nguồn `work/Youtube_9HUGSN5oB5o/source.mp4` (258 s, có sub?) và `work/Youtube_ayJY9ieBuEU/source.mp4`; tạo một video `chorus` 50 s, rồi đo `render_incremental`: lạnh `max_s=0`, lạnh `max_s=10`, sửa 1 cue, sửa thẻ hook, sửa caption. **Điều kiện giữ thiết kế khối:** sửa 1 cue ≤ 40% thời gian lạnh-1-khối **và** QA ok **và** `test_chunk_seams_frame_exact` pass trên video thật. Nếu mối nối lỗi hoặc không đạt → đặt `CHUNK_MAX_S = 0` (đường lùi: một khối, vẫn có cache khoá nên sửa caption/hoàn tác ≈ 0 encode), ghi lý do vào `d3-results.md` và đánh dấu mục tiêu "chỉ encode khối bị đổi" là KHÔNG ĐẠT (không âm thầm hạ ngưỡng).
- [ ] **Step 5: Chạy** `pytest -q` toàn bộ → PASS.
- [ ] **Step 6: Commit** — `feat(d3): incremental chunked render with content-keyed cache`.

---

### Task 4: Bản nháp, hoàn tác/làm lại, hai tab (server-side, SQLite)

**Files:** Create `autoclip_vn/studio/drafts.py`, `tests/test_drafts.py`. Modify `autoclip_vn/studio/db.py` (SCHEMA), `autoclip_vn/studio/app.py` (endpoint), `autoclip_vn/cli.py` (`edit`).

**Interfaces:**
- Bảng mới trong `db.SCHEMA` (`CREATE TABLE IF NOT EXISTS`, di trú tự động như `jobs`): `edit_head(project TEXT PRIMARY KEY, rev INTEGER NOT NULL, head INTEGER NOT NULL)`, `edit_log(project TEXT, seq INTEGER, state TEXT NOT NULL, label TEXT DEFAULT '', ts REAL, PRIMARY KEY(project,seq))`, `drafts(project TEXT, name TEXT, state TEXT NOT NULL, updated REAL, PRIMARY KEY(project,name))`. `project` = đường dẫn tuyệt đối `out_dir` (ổn định qua các job `rerender`).
- Produces (`drafts.py`; trạng thái là **tài liệu đầy đủ** `plan_to_doc` ⇒ lịch sử sống qua các lần render, không phụ thuộc kế hoạch cơ sở):
  - `MAX_LOG=100`, `MAX_STATE_BYTES=262144`.
  - `@dataclass class DraftView: rev:int; state:dict; can_undo:bool; can_redo:bool; label:str`
  - `class Conflict(Exception): current: DraftView`; `class NothingToDo(Exception)`.
  - `get_view(project: str, base: Callable[[], dict]) -> DraftView` (chưa có lịch sử → khởi tạo snapshot 0 từ `base()` = `plan_to_doc(plan.json)`).
  - `push(project: str, state: dict, expect_rev: int, label: str = "") -> DraftView` (trạng thái giống hệt head → trả head, **không** tăng `rev`; cắt đuôi redo; giữ `MAX_LOG` snapshot gần nhất; state > `MAX_STATE_BYTES` → ValueError).
  - `undo(project, expect_rev) -> DraftView`, `redo(project, expect_rev) -> DraftView` (sai `rev` → `Conflict`; hết lịch sử → `NothingToDo`).
  - `save_named(project, name: str, state: dict) -> None` (tên 1–60 ký tự, ≤50 bản/dự án), `list_named(project) -> list[dict]` (`{name, updated}`), `load_named(project, name, expect_rev) -> DraftView` (push như một snapshot mới), `delete_named(project, name) -> None`.
- API (đều dưới middleware đăng nhập hiện có; `job_id` như `_project_dir`): `GET /api/projects/{id}/draft` → `{rev,state,can_undo,can_redo,label,named:[…]}`; `PUT /api/projects/{id}/draft` body `{state, expect_rev, label?}` → 200 `DraftView` hoặc **409** `{detail, current}`; `POST …/draft/undo|redo` body `{expect_rev}`; `GET|POST|DELETE …/drafts` (bản đặt tên) và `POST …/drafts/{name}/load`; `POST /api/projects/{id}/draft/render` body `{expect_rev}` → kiểm `clean_edits(state)` rồi `db.create("rerender", …, {"edits": state, "draft_rev": rev})`. State đi qua `clean_edits` trước khi lưu (dữ liệu xấu không vào lịch sử).
- CLI: `autoclip-vn edit <out_dir> --edits FILE.json [--aspect 1:1 ...]` — gọi thẳng `pipeline.rerender` (cùng `clean_edits`), in bước/cache từ tracer; `--print-doc` in `plan_to_doc` hiện tại (để viết `edits.json`).

- [ ] **Step 1: Failing tests** `tests/test_drafts.py` (tmp DB như fixture `client` của `tests/test_studio.py`): `test_push_undo_redo_roundtrip` (3 push → undo×2 → state đúng → redo → push mới cắt đuôi redo); `test_push_identical_state_is_noop`; `test_two_tabs_conflict` (tab A, B cùng `rev=3`; A push → `rev=4`; B push `expect_rev=3` → 409 + `current.state` của A; B push lại `expect_rev=4` → ok); `test_undo_stale_rev_conflict`; `test_history_cap_and_size_limit` (101 snapshot → còn 100, snapshot cũ nhất bị bỏ, undo hết cỡ 99 lần, state 300 KB → 422); `test_history_survives_render` (sau khi job `rerender` ghi `plan.json` mới, `GET draft` vẫn trả lịch sử, undo về trạng thái trước render, và render từ trạng thái đó ra đúng plan cũ — dùng stub render); `test_named_drafts_crud_limits`; `test_invalid_state_never_stored` (state `timeline` 9 đoạn → 422, `rev` không đổi); `test_draft_endpoints_require_auth` (khi đặt access_token); `test_cli_edit_applies_json` (CLI với plan tổng hợp + stub render).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `drafts.py` + endpoint + CLI.** `push/undo/redo/save` dùng một giao dịch `BEGIN IMMEDIATE` (nhiều tiến trình ghi; WAL + `busy_timeout` đã có) để so `rev` và ghi nguyên tử. Xoá job/dự án (`DELETE /api/jobs/{id}?files=true`) xoá luôn hàng `edit_*`/`drafts` của `out_dir` đó.
- [ ] **Step 4: Chạy** `pytest -q` toàn bộ → PASS.
- [ ] **Step 5: Commit** — `feat(d3): server-side drafts with undo/redo and optimistic concurrency`.

---

### Task 5: Xuất đa tỉ lệ, proxy xem thử, tương thích artifact thiếu

**Files:** Create `autoclip_vn/proxy.py`, `tests/test_proxy_export.py`. Modify `autoclip_vn/studio/runner.py` (`run_export`, job `proxy`, `STAGES`), `autoclip_vn/studio/app.py` (endpoint), `autoclip_vn/pipeline.py` (ghi `exports.json`), `autoclip_vn/cli.py` (`export`, `proxy`), `autoclip_vn/studio/validate.py`.

**Interfaces:**
- Produces:
  - `proxy.build_proxy(source: Path, out: Path, height: int = 360, fps: int = 15) -> Path` (`-vf scale=-2:{h},fps={fps}`, `libx264 -preset ultrafast -crf 32 -g {fps}` ⇒ nhảy theo giây, `aac -b:a 48k -ac 1`, `+faststart`; ghi nguyên tử).
  - `proxy.proxy_for(source: Path, store: Store, source_fp: str, *, max_minutes: float = 30.0) -> Path` (`Store stage="proxy" version=1 inputs={height,fps}`; nguồn dài hơn `max_minutes` → `ValueError("nguồn dài quá … phút")`; hai gọi đồng thời chỉ dựng một lần — đã có khoá của `Store`).
  - `runner.run_export(out_dir: Path, ratios: list[str]) -> dict` — **có `plan.json`** ⇒ `aspects.plan_for(plan, r)` + `render_incremental(..., ratio=r)` (xuất lặp lại hoặc sau undo ≈ 0 encode); tên `video_{r.replace(':','x')}.mp4`; ghi `exports.json` `{ratio: {file, plan_hash, built_at}}` (`plan_hash` = băm `plan.json`). **Không** có `plan.json` (lyricvideo/toppeaks/compare) ⇒ đường mờ-nền cũ, kết quả có `"layout": "blur"` và cảnh báo "bố cục nền mờ — concept này chưa có bố cục riêng"; Notcao ⇒ Task 6.
- API: `POST /api/projects/{id}/export` body `{ratio?: str, ratios?: list[str]}` (≤3, thuộc `{"4:5","1:1","16:9"}`; giữ `ratio` cũ; trả `{"id": …}`); `GET /api/projects/{id}/aspects` → `[{ratio, w, h, exists, stale, file?, layouts}]` cho cả 4 (9:16 = `video.mp4`; `stale` = `plan_hash` ≠ hiện tại); `GET /api/aspects` → `aspects.to_public()`; `POST /api/projects/{id}/proxy` → `{"ready": true}` hoặc `{"id": job}` (job kind `proxy`, bước `1_proxy`); `GET /api/projects/{id}/proxy.mp4` → `FileResponse` (hỗ trợ Range; 404 nếu chưa dựng; chỉ phục vụ file nằm trong `Store`, không nhận đường dẫn từ client); `POST /api/projects/{id}/render` nhận thêm `aspects: list[str]` — sau khi render 9:16 xong, job xuất các tỉ lệ đó trong cùng tiến trình.
- CLI: `autoclip-vn export <out_dir> --ratio 1:1 [--ratio 16:9]`, `autoclip-vn proxy <out_dir>`.

- [ ] **Step 1: Failing tests** `tests/test_proxy_export.py`: `test_export_each_ratio_uses_own_layout` (plan tổng hợp, ffmpeg `lavfi`: 3 tỉ lệ → kích thước đúng `Aspect`, `exports.json` có 3 mục, tệp không phải bản mờ-nền: khung 16:9 có logo ở góc trên trái, không có hoạ tiết giữa); `test_export_twice_is_cached` (lần 2: 0 lần `ffmpeg` encode); `test_export_after_rerender_marks_stale_and_removes_old_files` (hành vi cũ giữ nguyên); `test_export_missing_source_is_409` (xoá `source.mp4` → 409 "Nguồn đã bị dọn"); `test_export_missing_store_rebuilds_chunks` (xoá `.store/<fp>/vchunk` → vẫn xuất được, báo `cached=false`); `test_missing_gfx_is_regenerated` (xoá `gfx/*.png`); `test_legacy_export_ratio_param`; `test_export_non_plan_project_flags_blur_layout`; `test_export_rejects_9x16_and_unknown_ratio` (422); `test_second_render_waits_for_first` (hai job cùng `out_dir`: worker không chạy chồng — dùng `db.out_dir_busy` có sẵn); `test_proxy_single_flight` (hai luồng cùng `proxy_for` → `ffmpeg` gọi 1 lần); `test_proxy_range_206` (`Range: bytes=0-99` → 206, `Content-Range` đúng); `test_proxy_too_long_422`; `test_proxy_dimensions_and_keyframes` (ffprobe: chiều cao 360, GOP ≤ fps).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài** `proxy.py`, `run_export`, endpoint, CLI. Cảnh báo/lỗi thiếu artifact dùng `HTTPException(409, …)` ở API và `EditError` ở thư viện; thư mục `gfx/` thiếu → `render_incremental` tự vẽ lại.
- [ ] **Step 4: Chạy** `pytest -q` toàn bộ → PASS.
- [ ] **Step 5: Commit** — `feat(d3): multi-aspect export, preview proxy, artifact-missing handling`.

---

### Task 6: Chỉnh tay Đo nốt cao (artifact `notcao_edit.json`) + bố cục Notcao theo tỉ lệ

**Files:** Create `autoclip_vn/notcao_edit.py`, `tests/test_notcao_edit.py`. Modify `autoclip_vn/concepts/notcao.py` (ghi artifact; tách `compose(...)` dùng lại), `autoclip_vn/studio/validate.py` (`clean_notcao_edits`), `autoclip_vn/studio/{app,runner}.py`, `autoclip_vn/studio/drafts.py` (state Notcao dùng chung bảng, khoá `kind`), `autoclip_vn/cli.py` (`edit` nhận dự án Notcao).

**Interfaces:**
- Artifact `out_dir/notcao_edit.json` (ghi nguyên tử ở cuối `qa_stage` của concept; **không** đổi hành vi concept; dự án cũ không có file → API trả 409 "dự án này tạo trước D3, hãy chạy lại để chỉnh tay"):
  - `class NotcaoEdit(BaseModel)`: `version:int=1; source:{path,fp,width,height,content_box,title,uploader}; window:{start,end}; series:{t0:float,dt:float,midi:list[float|None]}` (chuỗi cao độ **đã gộp** quét cả bài + đo lại trong cửa sổ, 50 Hz, làm tròn 0,01 bán cung; NaN → null; `merge_series(scan_ts, scan_midi, ref_ts, ref_midi) -> dict` ưu tiên bản đo lại); `events:list[{start,end,midi}]` (thời gian nguồn); `copy:{song,artist,hook,callout,caption,hashtags}`; `brand:str`; `lines:list[{text,start,end}]` (tương đối cửa sổ); `y_range:{lo,hi}|None`.
  - `peak` **luôn suy ra** = sự kiện có `midi` lớn nhất (đồng hạng: giữ lâu hơn); không có trường `peak` tự do.
  - `load(out_dir) -> NotcaoEdit`, `save(out_dir, data: NotcaoEdit) -> None`, `to_panel_data(d: NotcaoEdit) -> PanelData`.
  - `clean_notcao_edits(raw: dict) -> dict` (khoá: `hook, callout, song, artist, brand, window{start,end}, events[{start,end,midi}], y_range{lo,hi}, lines|cues, caption, hashtags`; `events` ≤200, mỗi sự kiện `end-start ≥ 0.2`, `36 ≤ midi ≤ 96`; `window` 10..90 s; `y_range` `12 ≤ hi-lo ≤ 48`).
  - `apply_notcao_edits(d: NotcaoEdit, edits: dict) -> tuple[NotcaoEdit, list[str]]` (cảnh báo, ví dụ "hook còn nhắc nốt cũ A5"); `window` ngoài `[series.t0, series.t0+len*dt]` hoặc ngoài độ dài nguồn → `EditError("cửa sổ vượt vùng đã đo — hãy chạy lại concept")`; sự kiện ngoài cửa sổ bị loại + cảnh báo; sự kiện chồng nhau cùng nốt hợp nhất, khác nốt cắt đuôi như cue.
  - `rerender_notcao(out_dir: Path, edits: dict, *, ratios: tuple[str,...] = ("9:16",)) -> dict` — panel dựng qua `Store stage="panel"` khoá = băm (`PanelData` tuần tự hoá + song/artist + `PANEL_VERSION`): hoàn tác/đổi hook không vẽ lại panel; cắt cảnh/mặt qua `plan_clips_cached` (ctx nhỏ dựng bởi `engine.mini_ctx(source_path, work_root) -> Ctx` mới); ghép bằng `notcao.compose(ctx_like, aspect)` dùng `Aspect.notcao` (video + panel co đều, không méo); video/artifact chỉ thay sau khi thành công.
- API: `GET /api/projects/{id}/notcao` (artifact rút gọn: không trả `series` đầy đủ mà trả `series_preview` 5 Hz cho vẽ canvas); `POST /api/projects/{id}/render` nhận payload Notcao khi dự án có `notcao_edit.json` (nhánh theo file, một endpoint); `export` Notcao dùng `Aspect.notcao` (4:5, 1:1, 16:9 như bảng Task 2).

- [ ] **Step 1: Failing tests** `tests/test_notcao_edit.py` (dùng `tests/engine_stubs.install` như `test_engine.py`; không GPU/mạng): `test_notcao_run_writes_edit_artifact` (job Notcao stub → `notcao_edit.json` hợp lệ, `events` khớp `sustained_notes`, `peak` suy ra = `pick_window.pk`); `test_merge_series_prefers_refined`; `test_notcao_events_validation` (parametrize: `midi` 20/120, `end-start<0.2`, 201 sự kiện, NaN → 422); `test_notcao_peak_change_warns_hook` (nâng một nốt lên cao hơn đỉnh → `peak` đổi, cảnh báo hook cũ); `test_notcao_window_outside_series_422`; `test_notcao_events_outside_window_dropped_with_warning`; `test_rerender_notcao_reuses_panel_on_hook_change` (đổi hook → panel không vẽ lại: đếm `render_panel`; đổi một nốt → vẽ lại 1 lần; undo → 0 lần); `test_rerender_failure_keeps_old_files`; `test_notcao_aspect_compose_geometry` (với 4 tỉ lệ, lệnh ffmpeg dựng đúng kích thước đầu ra, `scale` panel đồng nhất `panel_scale`); `test_notcao_old_project_409`.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài** artifact + áp chỉnh sửa + `compose` tách khỏi `render_stage` (khẳng định cũ của `tests/test_engine.py` Notcao không đổi; bước có tên giữ nguyên để so sánh baseline).
- [ ] **Step 4: Chạy** `pytest -q` toàn bộ → PASS.
- [ ] **Step 5: Commit** — `feat(d3): editable notcao artifact and per-aspect notcao layout`.

---

### Task 7: Giao diện timeline trong Studio (một `index.html`)

**Files:** Modify `autoclip_vn/studio/static/index.html`. Create `tests/test_timeline_js.py`. Dùng lại `tests/data/edit_vectors.json` (Task 1).

**Interfaces:**
- Trong `index.html` thêm `<script id="timeline-core">…</script>` — **thuần, không DOM, không fetch**, tự gắn `window.TL` (hoặc `module.exports` khi chạy trong node): 
  - `TL.LIMITS = {minSeg:3,maxSeg:120,maxSegs:8,maxTotal:300,minCue:0.3,maxCue:500,maxCueChars:300}` (đồng bộ `editing.py`, test so khớp).
  - `TL.applyOp(doc, op, ctx) -> {doc, warnings:[], error:null|string}` với `op ∈ {trim{id,edge:'in'|'out',to}, split{id,at}, remove{id}, add{start,end}, move{id,index}, cueMove{i,start}, cueResize{i,edge,to}, cueText{i,text}, cueAdd{at}, cueDel{i}, field{path,value}}`; `ctx = {srcDur, duration}`. Kéo đoạn → **ripple** cue của các đoạn sau (cue trong đoạn bị rút thì cắt) đúng như server.
  - `TL.layout(doc, pxPerSec) -> {segments:[{id,x,w,t0,t1}], cues:[…]}`; `TL.snap(t, points, tol)`.
  - `TL.previewAt(doc, plan, aspect, t) -> {segIndex, srcTime, cx, hook:{dark,highlight,alpha}|null, title, subtitle, cue|null, geometry:{…từ aspect}}` (alpha fade thẻ hook theo 0,35 s như `render.py`).
- UI (tiếng Việt, theo hệ thống `:root` hiện có): thay modal chỉnh sửa bằng bố cục 3 vùng — **Xem nhanh** (proxy `<video>` + lớp phủ DOM vẽ thẻ hook/tiêu đề/lời/khung kênh theo `/api/aspects`, chọn tỉ lệ; phát tuần tự các đoạn bằng nhảy `currentTime` khi chạm cuối đoạn; hộp crop bám mặt vẽ từ `crop.keys`), **Timeline** (thanh đoạn có tay nắm vào/ra, kéo thả, nút Tách/Xoá/Thêm/Đổi thứ tự bằng kéo; vệt lời dưới có cue kéo/giãn/sửa chữ tại chỗ; phím tắt `Space`, `S` tách, `Delete`, `Ctrl+Z`, `Ctrl+Shift+Z`), **Thuộc tính** (hook, kênh, bố cục theo `layouts` của tỉ lệ, caption, hashtag; với Notcao: bảng nốt + canvas cao độ từ `series_preview` để chỉnh/thêm/xoá nốt). Thanh trạng thái: Hoàn tác/Làm lại (gọi API Task 4 sau khi thả chuột, debounce 300 ms), danh sách bản nháp, "Lưu nháp", chấm `rev`. Xung đột 409 → thanh cảnh báo "Bản nháp đã đổi ở tab khác — Tải bản mới / Ghi đè". Nút **Render thật** (chạy `draft/render`, nêu rõ thời gian dự kiến theo `runs` gần nhất, không hứa tức thì) và **Xuất 4:5 / 1:1 / 16:9** (trạng thái cũ/mới từ `/aspects`). Chưa có proxy → nút "Tạo bản xem nhanh" (job `proxy`).

- [ ] **Step 1: Failing tests** `tests/test_timeline_js.py` (`skipif` thiếu `node`): trích khối `timeline-core` từ `index.html` bằng regex, chạy bằng `node -e` (vm), nạp `edit_vectors.json`: `test_timeline_core_matches_vectors` (mọi vector: `ok/segments/cues/error` khớp), `test_limits_match_python` (so `TL.LIMITS` với hằng `editing.py`), `test_ripple_cues_on_trim`, `test_previewat_hook_fade_and_cue_lookup`, `test_preview_update_budget` (10 000 lần `previewAt` trên plan 8 đoạn/500 cue < 16 ms trung bình), `test_html_has_single_script_and_no_external_assets` (không `<script src>`/`<link href>` ngoài, không `fetch` trong `timeline-core`).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài lõi JS** trước, rồi UI. Giữ tên phần tử/hàm hiện có (`api`, `toast`, `openEditor`) để không vỡ các tab khác; ID `#modal/#editor` giữ.
- [ ] **Step 4: Chạy** `pytest tests/test_timeline_js.py -q` và `pytest -q` toàn bộ → PASS.
- [ ] **Step 5: Kiểm bằng trình duyệt thật** (bắt buộc, không chỉ test): `AUTOCLIP_DATA=$(mktemp -d) autoclip-vn serve --port 8799`; nạp một dự án `chorus` từ `work/…`; chụp màn hình: (a) timeline + xem nhanh ở 4 tỉ lệ, (b) kéo tay nắm đoạn + Ctrl+Z, (c) hai tab xung đột 409, (d) form Notcao. Cửa sổ hẹp 390 px không vỡ bố cục (không cần tối ưu di động, chỉ không hỏng). Lưu ảnh nhỏ vào `docs/superpowers/bench/d3-frames/`. Không dùng cổng 8765.
- [ ] **Step 6: Commit** — `feat(d3): timeline editor UI with instant overlay preview on low-res proxy`.

---

### Task 8: Nghiệm thu trên video thật + tài liệu

**Files:** Create `docs/superpowers/bench/d3-results.md`. Modify `autoclip_vn/bench.py` + `autoclip_vn/cli.py` (`bench d3`), `README.md` (mục chỉnh sửa/tỉ lệ), spec mục 6 (đánh dấu D3).

**Interfaces:** `bench.run_d3_bench(source: str, work_dir: Path, out_dir: Path, *, ratios: tuple[str,...] = ("4:5","1:1","16:9")) -> dict` → `{"cold": {...}, "edits": {name: {"seconds", "chunks_encoded", "chunks_total", "cached_audio"}}, "exports": {ratio: {"cold_s","warm_s","qa"}}, "proxy": {"seconds","mb"}, "api": {"push_p95_ms","undo_p95_ms"}}`; CLI `autoclip-vn bench d3 <source> [--out FILE]`.

- [ ] **Step 1: Nguồn nghiệm thu (CPU, không GPU):** `work/Youtube_9HUGSN5oB5o/source.mp4` (258 s, 1080p), `work/Youtube_8YIujFa7ucI/source.mp4` (340 s), `work/Youtube_ayJY9ieBuEU/source.mp4` (536 s) và `work/Youtube_NYvJ3m0M9r8/source.mp4` (246 s) — gồm ít nhất 1 bài có phụ đề và 1 bài không (như D2). Mỗi nguồn: tạo `chorus` (và `notcao` trên ≥2 nguồn), rồi chạy chuỗi chỉnh: sửa caption; sửa thẻ hook; sửa 1 cue; kéo `end` đoạn 2 lùi 2 s; thêm một đoạn mới 8 s; hoàn tác ba lần rồi làm lại; xuất 4:5/1:1/16:9 lạnh rồi ấm; dựng proxy; Notcao: đổi hook, đổi một nốt, đổi cửa sổ ±4 s.
- [ ] **Step 2: Ngưỡng nghiệm thu (ghi ĐẠT/KHÔNG ĐẠT trung thực, không hạ ngưỡng):** (1) sửa caption/hashtag: 0 khối encode, ≤ 5 s tổng; (2) sửa 1 cue: ≤ 40% thời gian render lạnh 1 khối **và** chỉ khối chứa cue encode lại; (3) sửa thẻ hook: chỉ khối đầu; (4) hoàn tác về trạng thái đã render: 0 encode; (5) xuất lại cùng tỉ lệ ấm: ≤ 5 s; (6) cả 4 tỉ lệ ra QA `ok` đúng kích thước, LUFS ±2 quanh −14; mắt kiểm khung hình mỗi tỉ lệ (chữ không tràn/che mặt, khung kênh không đè nội dung) và ghi nhận xét; (7) cập nhật lớp phủ xem nhanh ≤ 16 ms/khung (node, `test_preview_update_budget` + đo trên Chrome thật); (8) API push/undo p95 ≤ 50 ms với 100 snapshot; (9) Notcao: đổi hook không vẽ lại panel, thời gian dựng lại so với job gốc; (10) không OOM, không tiến trình/`.part` mồ côi, `gc` sau chuỗi chỉnh không xoá nhầm khối còn dùng. Ghi rõ thời gian render thật (10–55 s) — **không** tuyên bố tức thì ngoài lớp phủ trên proxy.
- [ ] **Step 3: Viết `d3-results.md`:** bảng số đo (lạnh/ấm, khối encode/tổng), kích thước đĩa mỗi lần chỉnh (cần `gc` thế nào), khung hình chụp mỗi tỉ lệ, lỗi thật tìm thấy và đã sửa, hạn chế còn lại (độ lệch A/V ≤1 khung/khối, panel Notcao co đều ở tỉ lệ khác, xem nhanh dùng font hệ thống nên chỉ gần đúng, mối nối khối nếu `CHUNK_MAX_S=0`), mục không đạt.
- [ ] **Step 4:** `README.md` thêm mục "Chỉnh timeline & xuất nhiều tỉ lệ" (API/CLI/phím tắt); spec mục 6 ghi tiến độ D3. `pytest -q` toàn bộ pass; commit — `docs(d3): acceptance results and README`.

---

## Self-review

- Phủ spec D3: kéo vào/ra + đổi/thêm/xoá đoạn + sửa sub theo thời gian (T1 mô hình, T7 UI), xem trước tức thì chỉ lớp phủ trên proxy thấp (T5 proxy, T7), hoàn tác/làm lại + nháp server-side (T4), chỉnh tay Notcao + artifact panel (T6), 4 tỉ lệ có bố cục riêng (T2, T5, T6), render lại chỉ bước/khối bị ảnh hưởng (T3 + cổng đo), nghiệm thu trên video thật (T8). Không có chỗ nào hứa < 3 s cho render thật.
- Phụ thuộc: T1 → T3, T4, T7 (vector dùng chung); T2 → T3, T5, T6; T3 → T5; T4 → T7; T5 → T6, T7. T1/T2 độc lập có thể làm song song; T6 độc lập với T4/T7 sau T2+T5.
- Chữ ký nhất quán: `plan_to_doc/clean_edits/apply_edits` định nghĩa ở T1 và chỉ được dùng lại; `Aspect/plan_for` ở T2; `render_incremental/store_for` ở T3; `Conflict/push/undo` ở T4. Mọi Review Focus đều có test thuộc một task cụ thể (xem danh sách).
- Rủi ro đã nêu trong kế hoạch: khối `-c copy` có thể lỗi mối nối trên video thật (cổng đo T3 Step 4 + đường lùi `CHUNK_MAX_S=0`); đĩa tăng do khối cache (T8 báo cáo + `gc` LRU hiện có); thiếu font Be Vietnam Pro trên trình duyệt (xem nhanh chỉ gần đúng, ghi rõ).
