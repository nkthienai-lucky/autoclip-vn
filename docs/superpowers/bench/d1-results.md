# Nghiệm thu D1 (`d1-parallel-core`)

Ngày: 2026-12-02 · Nhánh kiểm: `d1-parallel-core` (`9288f11`, worktree `/home/ad1/Code/autoclip-vn-wt/acc`) · Mốc đối chiếu: `baseline-pre-d1` (`7d3fd63`, worktree `/home/ad1/Code/autoclip-vn-wt/acc_base`) và [baseline-2026-12-01.json](baseline-2026-12-01.json).
Phần cứng: RTX 5060 8GB (8151 MiB), 16 nhân CPU, WSL2, LLM chạy fallback offline.
Toàn bộ kiểm thử đơn vị/tích hợp trên `d1-parallel-core`: `pytest -q` → **258 passed in 80.50s**.

## Tóm tắt kết quả 7 hạng mục nghiệm thu

| # | Hạng mục | Ngưỡng | Kết quả đo | Trạng thái |
|---|---|---|---|---|
| 1 | Thông lượng 10 video `chorus` (cùng cache 3 nguồn) | ≥ 2× mốc `max_jobs=3` cũ | Cũ `max_jobs=3`: **612,8 s** (0,98 job/phút) · Mới `max_jobs=0` (auto=4): **272,4 s** (**2,25×**) · Mới `max_jobs=3`: **246,7 s** (**2,48×**) · Mới `max_jobs=1`: 442,3 s | **ĐẠT** |
| 2 | 4 job `notcao` đồng thời khi VRAM bị chiếm (~6,8 GB) | 0 lỗi OOM; GPU rơi về CPU hoặc xếp hàng | 4/4 `done` trong **248,3 s**; **0 OOM**; `peak_vram = 7042 / 8151 MiB` (hog chiếm 6788 MiB); **6 dòng `[fallback] ... -> CPU`** trên 3 job chạy mới (`pick_window`, `lyrics`) | **ĐẠT** |
| 3 | 2 job `chorus` cùng nguồn (`max_jobs=2`) | `audio_analysis` chạy 1 lần | Job 1: `audio_analysis cached=false` (8,14 s); Job 2: `cached=true` (8,15 s, chờ single-flight). `lyrics` cũng gộp single-flight tương tự (Job 2 `cached=false` 11,08 s, Job 1 `cached=true` 11,13 s) | **ĐẠT** |
| 4 | Chạy lại sau khi sửa hook (`card_dark`/`card_highlight`) | Các bước phân tích `cached`; tổng thời gian ≥ 5× nhanh hơn lần lạnh | Các bước phân tích đều `cached=true` (`ingest`, `audio_analysis`, `shots_faces`, `lyrics`: 36,87 s → **2,41 s**, **15,3×**). Tuy nhiên tổng thời gian chỉ giảm **73,2 s → 43,3 s** (**1,69×**; hoặc **4,95×** so mốc `notcao` lạnh 214,3 s) vì `render` ffmpeg mất **38,2 s** | **KHÔNG ĐẠT** (ngưỡng tổng ≥ 5×) |
| 5 | Huỷ job giữa `vocals` (SIGTERM) và `SIGKILL` runner | Không còn tiến trình `autoclip_vn`; `leases` rỗng sau 5 s; không có `.part`/artifact cụt | Tiến trình con tắt sạch (`0` procs sau **10,03 s** với SIGTERM→SIGKILL và **0,01 s** với SIGKILL); `0` file `.part`, artifact dở không được commit (`rerun` chạy lại `vocals` bình thường). **Ghi chú:** khi server rảnh không có job kế tiếp, `Worker` không tự gọi `reap()` nên `leases_before_reap` còn 1–2 dòng ở 1 s sau kill và chỉ về `0` sau khi gọi `LeaseClient.reap()` | **ĐẠT MỘT PHẦN** (xem ghi chú lease khi rảnh) |
| 6 | Chạy liên tiếp 50 job (`single`, `max_jobs=0`) | Không OOM, không rò lease | **50/50 `done`** trong **554,8 s** (~11,1 s/job); **0 OOM**, `leases = 0`, `waiters = 0`, `procs = 0`, `.tmp/.part = 0`. *(Lần chạy thử trước đó trên `/tmp` tmpfs 12 GB gặp `ENOSPC` vì tích luỹ output cũ của các bài test trước.)* | **ĐẠT** |
| 7 | `qa.json` của 3 nguồn không tệ hơn mốc (`ok`, LUFS ±0,2) | `ok` không giảm, `|ΔLUFS| ≤ 0,2` | **3/3 nguồn `chorus`:** `ok` giống hệt (`False/True/True`, nguồn 0 có đoạn đen gốc `14.5–16.73s` ở cả hai bản), `duration` giống hệt (`39.149s`, `39.568s`, `41.238s`), `ΔLUFS = 0,0` (`-13,8`, `-13,3`, `-13,0`). **`notcao` (nguồn 0):** mới `ok=True`, `duration=32,0s`, `-14,8 LUFS` vs mốc `ok=True`, `duration=32,0s`, `-16,0 LUFS` (gần mục tiêu -14 LUFS hơn vì bản mới chọn đoạn cao trào sạch `286.68→318.68s`) | **ĐẠT** |

---

## Chi tiết các phép đo & đối chiếu với mốc

### 1. Thông lượng 10 video `chorus` (3 nguồn đã warm cache trước)
- **Chuẩn bị nguồn cache:** pre-warm 3 nguồn (`Youtube_ayJY9ieBuEU`, `Youtube_gJHSDZfJrRY`, `Youtube_9HUGSN5oB5o`) bằng `max_jobs=1`:
  - `acc_base`: `232,1 s` (`work_base`).
  - `acc`: `218,1 s` (`work_new`, `shots_faces` cũng được lưu cache vào `.store` nên các job sau tái sử dụng được).
- **10 job `chorus` (`duration=40, segments=2`, mỗi job có `card_dark`/`card_highlight` riêng):**
  - `acc_base` (`max_jobs=3`): `wall = 612,8 s`, `peak_vram = 5710 MiB`, `max_load1 = 27,86`, `0 OOM`.
  - `acc` (`max_jobs=0` → `auto_max_jobs = 4`): `wall = 272,4 s` (**2,25×** so với `acc_base max_jobs=3`), `peak_vram = 764 MiB`, `max_load1 = 14,48`, `0 OOM`.
  - `acc` (`max_jobs=3`): `wall = 246,7 s` (**2,48×**), `peak_vram = 764 MiB`, `max_load1 = 15,52`, `0 OOM`.
  - `acc` (`max_jobs=1`): `wall = 442,3 s` (**1,39×**), `peak_vram = 255 MiB`, `max_load1 = 9,21`, `0 OOM`.
- Lưu ý: `max_jobs=3` (246,7 s) nhỉnh hơn `auto=4` (272,4 s) khoảng 10% trên máy 16 nhân vì ít tranh chấp băng thông/NVENC khi 4 ffmpeg chạy cùng lúc, nhưng cả hai đều vượt xa ngưỡng ≥ 2×.

### 2. 4 job `notcao` đồng thời khi GPU bị chiếm (~6,8 GB VRAM)
- Tiến trình chiếm VRAM giữ `6,5 GiB` (`nvidia-smi` báo `6788 / 8151 MiB` trước khi chạy và suốt lúc chạy, `peak_vram = 7042 MiB`).
- Chạy 4 job `notcao` (`duration = 32..38 s`, `pre_roll = 22..25 s`) với `max_jobs=0` (`max_runners = 4`):
  - Cả 4 job hoàn tất (`wall = 248,3 s`, `oom_jobs = 0`).
  - Job 1 trùng cache `pick_window`/`lyrics` từ lần đo `c7n` trước đó nên chạy xong trong `39,5 s`; 3 job còn lại (`245,9 s`, `122,7 s`, `138,6 s`) đều hết hạn chờ GPU, tự chuyển sang CPU (`[fallback] pick_window -> CPU (hết thời gian chờ VRAM)` và `[fallback] lyrics -> CPU (hết thời gian chờ VRAM)`), tổng 6 dòng fallback, 0 OOM.

### 3. Hai job `chorus` cùng nguồn (cache lạnh trên `work_c3`, `max_jobs=2`)
- Tổng tường: `86,1 s` (Job 1: `85,1 s`, Job 2: `84,8 s`).
- `ingest`: Job 1 `cached=false` (`0,20 s`), Job 2 `cached=true` (`0,21 s`).
- `audio_analysis`: Job 1 `cached=false` (`8,14 s`), Job 2 `cached=true` (`8,15 s`, chờ single-flight rồi đọc kết quả đã commit).
- `lyrics`: Job 2 nhận khoá trước (`cached=false`, `11,08 s`), Job 1 chờ single-flight (`cached=true`, `11,13 s`).

### 4. Chạy lại sau khi sửa hook (`chorus`, `work_c4`, `max_jobs=1`)
- Lần 1 (lạnh): `73,2 s` (`audio_analysis` 6,70 s + `lyrics` 9,70 s + `shots_faces` 20,47 s + `render` 42,45 s + các bước nhỏ).
- Lần 2 (đổi `card_dark`/`card_highlight`): `43,3 s`:
  - Toàn bộ bước phân tích đều `cached=true`: `ingest` `0,16 s`, `audio_analysis` `0,01 s`, `shots_faces` `0,03 s`, `lyrics` `2,21 s` (tổng phần phân tích giảm từ `36,87 s` xuống `2,41 s`, nhanh hơn **15,3×**).
  - Tuy nhiên `render` vẫn phải mã hoá lại toàn bộ video 40s 1080×1920 (`38,20 s`), chiếm 88% thời gian chạy lại. Vì vậy tổng thời gian chỉ nhanh hơn **1,69×** (lạnh→ấm trên cùng `chorus`), không đạt ngưỡng đề xuất `≥ 5×` cho tổng job.
  - **Đề xuất:** giữ nguyên ngưỡng hoặc tách rõ ngưỡng cho *phần phân tích* (≥ 5×, thực tế đạt 15,3×); với *tổng thời gian sửa chữ/hook*, muốn đạt ≥ 5× cần xem trước tức thì bằng overlay trên trình duyệt (thuộc D3) hoặc chỉ encode lại đoạn đầu có thẻ hook và `concat -c copy` phần còn lại.

### 5. Huỷ job giữa `vocals` (SIGTERM & SIGKILL)
- **SIGTERM (`w.cancel(jid)`):** `vocals` xuất hiện sau `4,2 s`; chờ `3 s` rồi gọi `cancel`. Runner giữ tối đa `10 s` grace cho `ctx.cancel` rồi kết thúc sạch ở `10,03 s`; `procs_after = []`, `job_status = "canceled"`.
- **SIGKILL (`os.kill(pid, SIGKILL)`):** tiến trình mất ngay sau `0,01 s`; `procs_after = []`, `job_status = "failed"` (`Tiến trình thoát với mã -9`).
- **Tình trạng artifact & lease:**
  - Không có file `.part` hay artifact lỗi nào được commit vào manifest; chạy lại ngay sau đó tạo job mới sạch sẽ (`done`, `vocals` chạy lại không đọc nhầm file dở, thư mục `.tmp-<pid>` cũ được dọn).
  - Sau SIGKILL (hoặc SIGTERM leo thang SIGKILL), thư mục tạm `.tmp-<pid>` vẫn nằm trong `.store/...` cho đến lần chạy lại cùng key hoặc `autoclip-vn gc`.
  - Về `leases`: `check5` đo ở ~1 s sau khi tiến trình tắt thấy `leases_before_reap = 1` (term) và `2` (kill), về `0` ngay khi gọi `LeaseClient.reap()`. Trong mã hiện tại `Worker._loop`/`_pump` chưa tự gọi `reap()` khi server rảnh (chỉ `engine.run_job` và `LeaseClient.acquire` gọi `reap()`), nên nếu server hoàn toàn rảnh sau một lần SIGKILL thì dòng lease chết sẽ chờ tới job kế tiếp hoặc lần dọn thủ công. Đã ghi nhận để triage ở final review.

### 6. Soak 50 job liên tiếp (`single`, `duration=20 s`, `max_jobs=0`)
- 50/50 job `done` trong `554,8 s` (~11,1 s/job hiệu dụng, `max_runners = 4`, `peak_vram = 764 MiB`, `max_load1 = 28,92`).
- `oom_jobs = 0`, `fallback_lines = 0`, `leases = 0`, `lease_waiters = 0`, tiến trình còn sót = `0`, file `.tmp*`/`.part*` còn sót = `0`.

### 7. Chất lượng đầu ra `qa.json` (3 nguồn `chorus` + `notcao`)
- `chorus` (so khớp job `j0`, `j1`, `j2` từ lần chạy 10 job trên `acc` vs `acc_base`):
  - Nguồn 0 (`Youtube_ayJY9ieBuEU`): `ok = False` ở cả hai (cùng đoạn đen `[14.5, 16.733333]` có sẵn trong MV gốc), `dur = 39.149 s` vs `39.149 s`, `LUFS = -13.8` vs `-13.8` (`Δ = 0.0`), `layout = stack`, danh sách shot/crop trùng khớp 100%.
  - Nguồn 1 (`Youtube_gJHSDZfJrRY`): `ok = True` ở cả hai, `dur = 39.568 s` vs `39.568 s`, `LUFS = -13.3` vs `-13.3` (`Δ = 0.0`), `layout = stack`, shot/crop trùng khớp 100%.
  - Nguồn 2 (`Youtube_9HUGSN5oB5o`): `ok = True` ở cả hai, `dur = 41.238 s` vs `41.238 s`, `LUFS = -13.0` vs `-13.0` (`Δ = 0.0`), `layout = stack`, shot/crop trùng khớp 100%.
- `notcao` (nguồn 0 `Youtube_ayJY9ieBuEU`, `duration=32.0, pre_roll=22.0`):
  - `acc` (`d1-parallel-core`): `wall = 76,0 s`, `peak_vram = 6506 MiB`, `ok = True`, `dur = 32,0 s`, `LUFS = -14,8`, `issues = []`.
  - `acc_base` (`baseline-pre-d1`): `wall = 153,0 s`, `peak_vram = 7858 MiB`, `ok = True`, `dur = 32,0 s`, `LUFS = -16,0`, `issues = []`.

## Quyết định kiến trúc đã chốt trong D1
- **Worker GPU thường trú:** từ chối ([d1-resident-worker-decision.md](d1-resident-worker-decision.md)) — chi phí nạp Demucs/CREPE nhỏ, lease giữ 3 mô hình ~5,6 GB (71% VRAM) vượt ngưỡng 60%.
- **Cổng Rust cho `pitch_panel`:** từ chối ([d1-rust-gate.md](d1-rust-gate.md)) — thay bằng vẽ + encode đa tiến trình `spawn` trong `render_panel` (8,08 s → 4,28 s = 1,89×; phần vẽ chỉ còn 1,13 s trên sàn encode 3,15 s ≈ 1,9% thời gian ấm, trần tăng tốc tối đa 1,36× < 2×).
