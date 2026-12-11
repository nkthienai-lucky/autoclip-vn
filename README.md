[![CI](https://github.com/nkthienai-lucky/autoclip-vn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkthienai-lucky/autoclip-vn/actions/workflows/ci.yml)

# autoclip-vn

![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![SQLite WAL](https://img.shields.io/badge/storage-SQLite%20WAL-003B57)

## For developers

*Hướng dẫn sử dụng cho người dùng (tiếng Việt) nằm ngay bên dưới phần này.*

**Problem.** Vietnamese music and showbiz channels cut short vertical clips (9:16, about 50 s) out of music videos and
live performances by hand: find the chorus or the high note, crop to the singer's face, burn in karaoke subtitles,
add a hook card, normalise loudness. AutoClip-VN automates that from a YouTube link or a local file. It is
self-hosted and runs on the user's own machine (CPU-only, or one consumer GPU), driven from a CLI or a web Studio.

**Backend architecture**

- **FastAPI Studio** (`autoclip_vn/studio/app.py`): REST API plus a static web UI. `serve` refuses to bind beyond localhost
  without an access token (unless `--allow-no-token` is passed); the browser authenticates with an `httponly` cookie.
- **Job queue with process isolation** (`studio/worker.py`, `studio/runner.py`): jobs are rows in SQLite; a worker
  thread starts each job in its own subprocess, up to `max_jobs` at a time, so cancelling a job kills its process tree
  and a finished job releases its GPU memory.
- **SQLite in WAL mode as the only datastore** (`studio/db.py`): jobs, stage runs, drafts with optimistic revisions,
  webhook/automation outboxes and the publish queue. Read-compare-write goes through `BEGIN IMMEDIATE` transactions,
  so the server, job subprocesses and the CLI can write concurrently. [ADR-0001](docs/adr/0001-sqlite-wal-job-store.md)
- **Cross-process lease scheduler** (`sched.py`): each stage reserves VRAM, CPU threads, RAM, network slots and NVENC
  sessions from a machine-wide budget kept in the same database; leases of dead processes are reaped by PID.
  [ADR-0002](docs/adr/0002-cross-process-lease-scheduler.md)
- **Progress over Server-Sent Events** (`GET /api/events`, `GET /api/jobs/{id}/events`).
  [ADR-0003](docs/adr/0003-sse-for-job-progress.md)
- **Pipeline engine** (`engine.py`, `graph.py`, `store.py`): each job type is a DAG of stages run on a thread pool
  with GPU→CPU fallback; stage outputs go to a content-keyed artifact store with atomic writes, and the final render is
  split into cached chunks so an edit re-encodes only the affected part.
  [ADR-0004](docs/adr/0004-stage-graph-and-content-keyed-cache.md)

Around this core: outbound webhooks signed with HMAC-SHA256 and delivered from a transactional outbox, Google
OAuth (PKCE) and Sheets logging, a Telegram bot, scheduled publishing, and an MCP server (`autoclip-vn mcp`).

**Tech stack:** Python 3.11–3.12 · uv · FastAPI + Uvicorn · Pydantic v2 · SQLite · httpx · Typer · ffmpeg (libass) ·
NumPy / librosa · OpenCV (YuNet face detection) · optional faster-whisper, ONNX Runtime, PyTorch (Demucs, CREPE) ·
pytest · GitHub Actions · Docker.

**Quick start (development)**

```bash
# Requirements: uv, ffmpeg built with libass. Node.js is optional (timeline JS tests skip without it).
uv sync                       # runtime deps + dev group (pytest); add `--group gpu` for the CUDA/PyTorch stack
uv run pytest                 # test suite
uv run autoclip-vn serve      # Studio on http://127.0.0.1:8765
```

**Design decisions:** [docs/adr/](docs/adr/) —
[SQLite WAL job store](docs/adr/0001-sqlite-wal-job-store.md) ·
[lease scheduler](docs/adr/0002-cross-process-lease-scheduler.md) ·
[SSE progress](docs/adr/0003-sse-for-job-progress.md) ·
[stage graph + cache](docs/adr/0004-stage-graph-and-content-keyed-cache.md) ·
[static ffmpeg in Docker](docs/adr/0005-static-ffmpeg-in-docker-image.md) ·
[secrets handling](docs/adr/0006-secrets-in-local-files.md).
The original design spec (Vietnamese) is
[docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md](docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md);
benchmark results are in [docs/superpowers/bench/](docs/superpowers/bench/).

---

Từ một link MV / video live (hoặc file cục bộ) → video **9:16 ~50s** theo phong cách kênh âm nhạc - showbiz:
khung thương hiệu viền vàng, thẻ hook giấy kem 5 giây (chữ IN HOA 2 màu), ghép 2 đoạn hay nhất (điệp khúc
đầu + cuối) căn theo câu hát, tiêu đề serif vàng/trắng cho từng phần, lời bài hát serif theo câu, bố cục
`fill` (crop dọc theo mặt) hoặc `stack` (video trên, nền mờ dưới), âm thanh -14 LUFS, ảnh bìa và caption.

## Chạy nhanh nhất (Portable 1-click & Container Kiri — không cần cài môi trường)

Dành cho người dùng cá nhân muốn tải về chạy ngay trên **Windows / macOS** (không cần tự cài Python, Git, ffmpeg hay cấu hình `.env`):

1. **Bản Native 1-click (nhẹ nhất, không cần Python/Git/ffmpeg/Docker):**
   - **Windows:** tải trình cài đặt **`AutoClip-VN-Setup-win-x64.exe`** (có sẵn tick chọn cài bản Gọn nhẹ hoặc cài thêm ONNX AI / Whisper offline / Modal SDK) hoặc bản chạy thẳng **`AutoClip-VN-win-x64.zip`** chứa **`AutoClip-VN.exe`**.
   - **macOS:** tải **`AutoClip-VN-macos-arm64.dmg`**, kéo **`AutoClip-VN.app`** vào *Applications* và mở.
   - **Linux:** tải **`AutoClip-VN-linux-x64.tar.gz`** và chạy `./start.sh`.
   - Khi thiếu sub YouTube, vào **Cài đặt → Nhận diện lời (STT)** bấm nút **⚡ Groq Free (`whisper-large-v3-turbo`)** (miễn phí, có word-timestamp tiếng Việt) hoặc vào **Cài đặt → Quản lý gói mở rộng (Add-ons)** để bấm cài thêm/gỡ bớt AI offline bất kỳ lúc nào.
   - Mọi kết nối (Google / YouTube Shorts 1-chạm, Bot Telegram 2-chiều, lịch tự động, Remote GPU Kaggle / Modal) đều cấu hình trực tiếp ngay trên giao diện Web.
2. **1-Container gọn nhẹ cho Kiri / Docker ([`docker-compose.kiri.yml`](docker-compose.kiri.yml)):**
   - Hỗ trợ đầy đủ [`kiri`](https://github.com/libracoder/kiri) (daemon ~15 MB, tự ngủ sau 60s rảnh) và Docker chuẩn, chỉ chạy **1 container duy nhất** (không bắt buộc `n8n` hay `.env`):
   ```bash
   ./scripts/run-kiri.sh          # Linux / macOS (tự nhận kiri hoặc docker compose)
   # Windows: scripts\run-kiri.bat (hoặc: kiri compose -f docker-compose.kiri.yml up -d)
   ```
   - ⚠️ Nếu chia sẻ công khai bằng `kiri share autoclip-vn`, hãy đặt **Mã truy cập (`access_token`)** trong *Tab Cài đặt* và bổ sung domain công khai (ví dụ `AUTOCLIP_ALLOW_HOSTS=...`) trước khi share.

## Studio (giao diện web)

```bash
uv run autoclip-vn serve                      # http://127.0.0.1:8765 (chạy local)
AUTOCLIP_TOKEN=matkhau uv run autoclip-vn serve --host 0.0.0.0   # chạy trên server, bắt buộc mã truy cập
```

Tab **Tạo mới** (nhiều concept: hai đoạn, một đoạn, đo nốt cao, bảng đỉnh nốt, video lời nhạc, so sánh giọng; nhạc nền/lồng tiếng/dịch phụ đề) → **Tìm nguồn** (tìm metadata YouTube, chấm điểm, luôn chờ duyệt) → **Hàng đợi** (tiến độ từng giai đoạn, log, huỷ/chạy lại) → **Thư viện** (xem video, sửa timeline, tải `.srt` đã dịch, xuất 1:1 / 4:5 / 16:9) → **Đăng & Lịch** (duyệt bản quyền bắt buộc, xuất gói ZIP sẵn sàng đăng, YouTube Shorts / TikTok) → **Cài đặt** (CPU/GPU, bộ mã hoá, LLM API, STT API, TTS API, nhạc nền CC0, thương hiệu, mã truy cập, **Remote GPU Kaggle / Modal / Colab / Server**).
Mọi khoá API model ngoài (**LLM / STT / TTS**) và tài khoản **Kaggle / Modal** đều thêm & sửa trực tiếp được trong **Tab Cài đặt** (lưu trong `data/settings.json` và `data/remote_gpu.json` mode `0600`, khoá bí mật được che khi gửi ra giao diện; OAuth kết nối kênh đăng lưu riêng ở `data/secrets.json` mode `0600`). Bản CPU cho server: `Dockerfile`.

**Tối ưu CPU (cài *Chỉ CPU*, Quét nốt cao = *Nhanh*):** làm mờ nền 1/4 độ phân giải (PSNR ~48 dB), mã hoá khối song song tôn trọng giới hạn luồng, tái sử dụng STFT/mel và cache `WhisperModel` LRU-1 trên CPU. Đo lạnh trên CPU 16 luồng (`CUDA_VISIBLE_DEVICES=""`): `chorus` 40s giảm từ `107.0s -> 44.2s` (**2.42×**), sửa caption trên timeline `1.42s` (0 khối encode lại), xuất `4:5` `8.37s`. Chi tiết: `docs/superpowers/bench/final-cpu-results.md`.

## Cài đặt tự động (1 bước — từ clone hoặc cài thẳng 1 dòng)

Script tự kiểm tra thư mục (nếu chưa có mã nguồn sẽ tự `git clone` từ GitHub), phát hiện CPU/GPU NVIDIA, cài gói ONNX nhẹ (không cần PyTorch) hoặc PyTorch GPU, tải sẵn model ONNX và bật giao diện tại `http://127.0.0.1:8765`:

```bash
# Cách 1 — Chạy 1 dòng trên máy trắng (Linux / macOS, tự clone vào ./autoclip-vn)
curl -LsSf https://raw.githubusercontent.com/nkthienai-lucky/autoclip-vn/main/install.sh | bash

# Cách 2 — Tự git clone rồi cài tương tác / chỉ định chế độ
git clone https://github.com/nkthienai-lucky/autoclip-vn.git
cd autoclip-vn
./install.sh                    # hỏi tương tác hoặc tự chọn onnx-cpu / onnx-gpu
./install.sh --mode onnx-cpu    # bản nhẹ cho máy không có GPU rời
./start.sh                      # mở lại Studio ở những lần sau
```

Trên **Windows**:
- Chạy 1 dòng trong PowerShell: `irm https://raw.githubusercontent.com/nkthienai-lucky/autoclip-vn/main/install.ps1 | iex`
- Hoặc `git clone https://github.com/nkthienai-lucky/autoclip-vn.git && cd autoclip-vn` rồi nhấp đúp `install.bat` (lần sau mở bằng `start.bat`).

| Chế độ | Dung lượng | Tách giọng & đo nốt | Đối tượng |
| :--- | :---: | :--- | :--- |
| `onnx-cpu` *(mặc định không GPU)* | ~700 MB | `UVR-MDX-NET` ONNX + `Swift-F0` / `FCPE` ONNX | VPS CPU, laptop thường |
| `onnx-gpu` *(mặc định có NVIDIA)* | ~1.5 GB | Dùng `onnxruntime-gpu` + NVENC, không cần PyTorch | PC có card NVIDIA |
| `pytorch-gpu` | ~7.5 GB | Đầy đủ Demucs, `torchfcpe`, export `fcpe.onnx` | Dev / tinh chỉnh model |

Quản lý model ONNX:
```bash
autoclip-vn models status       # xem model ONNX đã tải/export
autoclip-vn models download     # tải UVR-MDX-NET-Voc_FT.onnx & YuNet ONNX
autoclip-vn models export-fcpe  # export assets/models/fcpe.onnx (cần nhóm dev/gpu)
```

## Tăng tốc GPU từ xa (Kaggle T4 ×2 / TPU VM / Modal / Colab / Server) + Đổi tài khoản nhanh

Nếu máy cá nhân chạy bản nhẹ `onnx-cpu` (không có GPU rời), bạn vẫn có thể tận dụng **Kaggle GPU T4 ×2 / TPU VM miễn phí** (~30h GPU/tuần + ~20h TPU/tuần quota riêng mỗi tài khoản) hoặc **Modal Serverless GPU** (`$30/tháng` credit miễn phí, scale-to-zero về `$0`) bằng các script / notebook đóng gói sẵn trong [`notebooks/`](notebooks/). Xem hướng dẫn chi tiết từng bước tại [**`docs/remote-gpu-guide.md`**](docs/remote-gpu-guide.md).

1. **Local Studio + Kaggle GPU / TPU Worker 1-click ([`notebooks/kaggle_gpu_worker.ipynb`](notebooks/kaggle_gpu_worker.ipynb)):**
   - **Cách nhanh nhất (ngay trong Studio):** Vào **Cài đặt → Tăng tốc GPU / TPU từ xa**, chọn nền tảng `Kaggle`, điền **Kaggle Username** và **API Token (`KGAT_...` hoặc nội dung `kaggle.json`)**, chọn **GPU Tesla T4 ×2** (2×16 GB, tính 1:1 vào quota GPU ~30h/tuần) hoặc **TPU VM v5e-8** (quota riêng ~20h/tuần) cùng mốc tự ngắt (**15p / 20p / 30p / tuỳ chỉnh**), rồi bấm **Lưu & Khởi động GPU Kaggle**.
   - **Cách thủ công:** Upload notebook lên Kaggle (`Accelerator: GPU T4 x2`, bật `Internet On`), chạy 2 cell để lấy **Worker URL** + **Bearer Token** rồi dán vào Studio (hoặc chạy `autoclip-vn gpu-worker --idle-minutes 15` trên server GPU riêng).
   - Hỗ trợ lưu **nhiều tài khoản Kaggle / Modal / Colab / Server** trong `data/remote_gpu.json` (mode `0600`), theo dõi thời lượng phiên & ước tính quota tuần GPU/TPU (reset thứ Bảy 00:00 UTC), truyền tải FLAC cắt đúng đoạn âm thanh (giảm băng thông 15–90×) và cảnh báo khi đổi tài khoản lúc job đang chạy hoặc phiên cũ còn mở. Nếu Worker tắt hoặc rớt mạng, Studio tự động chuyển về ONNX CPU cục bộ.
2. **Modal Serverless GPU — Tự ngủ về `$0`, không cần tunnel rời ([`notebooks/modal_gpu_worker.py`](notebooks/modal_gpu_worker.py)):**
   - **Deploy 1-click trong Studio:**
     1. Lấy **Token ID (`ak-...`) + Token Secret (`as-...`)** tại *modal.com → Settings → API Tokens* (hoặc `modal token new` → `~/.modal.toml`).
     2. Cài SDK trên máy chạy Studio: `uv pip install -e ".[modal]"` (hoặc `uv pip install "modal>=1.0"`).
     3. Vào **Cài đặt → Tăng tốc GPU / TPU từ xa**, chọn **Modal Serverless**, dán token, chọn GPU (**T4 / L4 / A10G / L40S**) và mốc **scale-to-zero (1–20p, khuyên dùng 5p)** rồi bấm **Lưu & Deploy Modal GPU**. Studio tự mount `modal.Volume` (`autoclip-vn-models`) để cache model ONNX/Whisper và ước tính chi phí tháng.
   - **Chạy độc lập qua CLI:** `modal token new && AUTOCLIP_WORKER_TOKEN="mat-khau" MODAL_GPU=L4 modal deploy notebooks/modal_gpu_worker.py`, sau đó dán URL `https://...modal.run` + token vào Studio.
3. **Chạy trọn bộ trên Kaggle ([`notebooks/kaggle_studio.ipynb`](notebooks/kaggle_studio.ipynb)):** chạy cả giao diện Web Studio trực tiếp trên Kaggle kèm mã truy cập bảo vệ.

## Cài đặt thủ công

```bash
uv sync
cp .env.example .env   # điền LLM_BASE_URL / LLM_API_KEY / LLM_MODEL (OpenAI-compatible)
```

Yêu cầu: Python 3.11–3.12, `ffmpeg` có `libass` (NVENC tự dùng nếu có, không thì libx264).

## Dùng

```bash
uv run autoclip-vn make "https://www.youtube.com/watch?v=..." --brand "Tên kênh" --collection 12
uv run autoclip-vn make video.mp4 -d 45 -n 1 --layout stack \
    --card-dark "Nghe lại vẫn nổi da gà:" --card-highlight "đoạn này peak quá"

uv run autoclip-vn analyze "ytsearch1:tên bài hát"     # chỉ phân tích, không render
```

Kết quả nằm ở `out/<tên>_<giây>/`: `video.mp4`, `cover.jpg`, `caption.txt`, `plan.json`, `subs.ass`, `qa.json`, `debug.json`.

## Chỉnh timeline & xuất nhiều tỉ lệ

Trong **Thư viện → Chỉnh sửa**: timeline kéo điểm vào/ra từng đoạn, tách/xoá/thêm/đổi thứ tự đoạn, kéo/giãn/sửa
từng câu lời (nhấp đúp để sửa chữ), thuộc tính đoạn/hook/thương hiệu/caption, và form riêng cho Đo nốt cao (hook,
callout, cửa sổ, bảng nốt + kéo nốt trên đồ thị cao độ).

- **Xem nhanh (gần đúng)**: video proxy 360p + lớp chữ/khung vẽ ngay trong trình duyệt, đổi được 4 tỉ lệ. Chỉ lớp
  phủ là tức thì (font hệ thống, vị trí gần đúng). **Render thật** là nút riêng và mất thời gian thật (đo CPU 16
  luồng, clip ~50 s): job gốc render 20–74 s; sau khi đã có khối trong kho, sửa caption/hashtag 2–3 s (không
  encode), sửa thẻ hook hoặc một câu lời 5–12 s (chỉ encode khối ≤10 s chứa chỗ đổi), kéo điểm ra của một đoạn
  19–36 s. Lần chỉnh **đầu tiên** sau job gốc encode lại toàn bộ (25–72 s) vì job gốc render một lượt, chưa chia
  khối. Số đo: `docs/superpowers/bench/d3-results.md`.
- **Hoàn tác/làm lại + bản nháp** lưu trên server (100 bước gần nhất, bản nháp đặt tên). Hai tab cùng sửa: tab ghi
  sau nhận báo xung đột (409) và chọn *Tải bản mới* hoặc *Ghi đè*. Hoàn tác về trạng thái đã render thì render lại
  không encode khối nào.
- **Phím tắt**: Space phát/dừng, S tách đoạn tại đầu phát, Delete xoá mục chọn, Ctrl+Z hoàn tác,
  Ctrl+Shift+Z / Ctrl+Y làm lại.
- **Tỉ lệ**: 9:16 (`video.mp4`), 4:5, 1:1, 16:9 (`video_4x5.mp4`, …) có bố cục riêng (khung, vị trí chữ, cỡ chữ
  tự co). Bản xuất bị đánh dấu *cũ* khi plan đổi; xuất lại cùng tỉ lệ khi không đổi gì chỉ ghép khối đã có.

```bash
uv run autoclip-vn edit out/<dự án> --print-doc > doc.json   # tài liệu chỉnh sửa hiện tại
uv run autoclip-vn edit out/<dự án> --edits doc.json --aspect 4:5   # render lại phần đổi (+ xuất thêm 4:5)
uv run autoclip-vn export out/<dự án> --ratio 1:1 --ratio 16:9
uv run autoclip-vn proxy out/<dự án>                          # proxy 360p để xem nhanh
uv run autoclip-vn bench d3 video.mp4 --out kq.json             # nghiệm thu D3 trên một nguồn
```

API (Studio): `GET /api/projects/{id}/plan` · `GET|PUT /api/projects/{id}/draft` (`{state, expect_rev}`) ·
`POST .../draft/undo|redo|render` (`{expect_rev}`; rev cũ → 409 kèm `current`) · `GET|POST|DELETE .../drafts`
(bản nháp đặt tên) · `GET /api/aspects`, `GET .../aspects` · `POST .../export` (`{ratios:[…]}`) ·
`POST .../proxy`, `GET .../proxy.mp4` (hỗ trợ Range) · `GET .../notcao` (dự án Đo nốt cao).

Kho khối video (`work/.store/<nguồn>/vchunk`) lớn dần theo số lần chỉnh; dọn bằng `autoclip-vn gc --max-gb N --apply`
(không xoá gì vừa dùng trong 30 phút; khối bị dọn chỉ làm lần render sau encode lại).

## Concept "ĐO NỐT CAO" (`notcao`)

Video nửa trên (crop bám ca sĩ) + nửa dưới là đồ thị cao độ giọng hát chạy trực tiếp: nốt hiện tại, nốt
thấp/cao nhất, nốt giữ lâu nhất, chớp sáng và chữ to bật lên đúng lúc chạm nốt cao nhất. Câu hook do LLM
viết nhưng luôn dùng số đo thật.

```bash
# Cài thêm (GPU NVIDIA, CUDA 12.8):
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
uv pip install demucs==4.0.1 --no-deps && uv pip install dora-search einops julius lameenc openunmix pyyaml tqdm torchcrepe

uv run autoclip-vn notcao "LINK_VIDEO" --brand "Tên kênh"
```

Luồng: tách giọng (Demucs htdemucs) → quét cao độ cả bài (torchcrepe tiny) → tìm nốt cao nhất được giữ
(≥0,45s, sau ≥15s đầu bài) → chọn đoạn dẫn ~22s tới nốt đó, căn đầu câu hát → đo lại chính xác (crepe full)
→ cắt cảnh, crop → LLM viết hook/callout → vẽ panel (Pillow) → ghép ffmpeg → QA.

## Âm thanh, nhạc nền, lồng tiếng & dịch phụ đề (D4)

- **Chuẩn hoá âm lượng 2-pass `-14 LUFS`** (`audiomix.py`, đạt sai số ≤ ±1 LU và True Peak ≤ `-1.0 dBFS` qua `ebur128`).
- **Nhạc nền có giấy phép** (`music_dir` trong Cài đặt, bảng `licenses.json` / `licenses.csv`): tự khớp vòng lặp, ducking theo giọng/tiếng clip gốc, tắt nhỏ cuối clip. Xem nhanh: `uv run autoclip-vn music list`.
- **Lồng tiếng AI (TTS)**: chọn `espeak-ng`, `piper` (local) hoặc API tương thích OpenAI `/audio/speech`, tự chèn câu minh bạch giọng AI vào mô tả (`Giọng đọc AI...`). Thử nhanh: `uv run autoclip-vn tts say "Xin chào"`.
- **Dịch phụ đề (LLM)** giữ nguyên dấu thời gian, xuất sidecar `.srt`/`.ass` với font phù hợp CJK/Thái/Ả Rập/RTL:
  `uv run autoclip-vn translate out/<dự án> --to en,ja --burn en`.

## Tìm nguồn (`discover`) & Đăng bài (`publish`) (D5 / D6)

```bash
uv run autoclip-vn discover search "nhạc acoustic việt" --min-views 10000
uv run autoclip-vn discover approve 1 --kind chorus --ids 1,2 --yes

uv run autoclip-vn publish create 1 --platform export
uv run autoclip-vn publish approve 1 --copyright-ack
uv run autoclip-vn publish export-pack 1   # tạo publish_pack_1.zip (video, cover, caption, .srt, metadata)
```

- Mọi kết quả tìm nguồn chỉ lấy metadata và lưu ở trạng thái chờ duyệt (không tự chạy job).
- Mọi thao tác đóng gói ZIP hoặc đăng lên YouTube Shorts / TikTok bắt buộc qua bước duyệt + xác nhận bản quyền (`copyright_ack`). Khi bind `serve --host 0.0.0.0`, bắt buộc đặt `AUTOCLIP_TOKEN` / `access_token` (trừ khi truyền rõ `--allow-no-token`).

## Pipeline

| Bước | Module | Công cụ |
|---|---|---|
| Nạp nguồn (+ phụ đề YouTube json3) | `ingest.py` | yt-dlp |
| Beat, downbeat, năng lượng, độ lặp lại | `analysis/audio.py` | librosa |
| Tách giọng & đo cao độ | `analysis/vocals.py`, `analysis/onnx_ai.py` | UVR-MDX-NET ONNX, Swift-F0 / FCPE |
| Remote GPU Worker (tuỳ chọn) | `analysis/remote_gpu.py`, `kaggle_api.py`, `modal_api.py`, `gpu_worker.py` | Kaggle API (T4×2/TPU), Modal Serverless, FLAC slice |
| Chọn đoạn hay (điệp khúc/cao trào, khớp downbeat) | `select.py` | — |
| Cắt cảnh | `analysis/shots.py` | AdaptiveShotDetector (OpenCV) |
| Crop 9:16 theo mặt / nền mờ | `analysis/faces.py` | OpenCV YuNet |
| Lời theo từng từ | `analysis/lyrics.py` | phụ đề YouTube → faster-whisper |
| Câu hook, caption, hashtag | `llm.py` | API OpenAI-compatible (có fallback) |
| EditPlan JSON (hợp đồng planner ↔ renderer) | `models.py` | pydantic |
| Sub karaoke ASS | `subtitles.py` | pysubs2 + Be Vietnam Pro |
| Render | `render.py` | ffmpeg filter_complex, loudnorm |
| QA | `qa.py` | blackdetect, silencedetect, ebur128 |

## Tính năng mới trong v0.4.0

- **Viral Clips 1→N (`viral_clips`)**: tự động phân tích video dài / podcast (kết hợp heatmap, RMS & transcript) để trích xuất nhiều clip viral kèm điểm `virality / hook / story`, hỗ trợ duyệt chọn (`review_before_render`) trước khi render các job `single`.
- **8 Caption Presets & Brand Kit**: hỗ trợ 8 kiểu phụ đề (`classic`, `modern`, `hormozi`, `box_highlight`, `podcast_clean`, `mrbeast_pop`, `minimal_cinema`, `karaoke_neon`) và bộ Brand Kit tuỳ biến bảng màu, font (`Be Vietnam Pro` / `DejaVu Serif`), `font_scale`, `y_offset_pct` qua `/api/brand-kits`.
- **Split-Screen 2 người (`multi_layout`)**: chia khung dọc trên/dưới (`split` / `auto` / `stack` / `follow`) khi có 2 diễn giả tách rõ trong khung hình.
- **MCP Server (`autoclip-vn mcp`)**: `autoclip_vn.mcp_server` cung cấp công cụ cho AI Agent tạo job, kiểm tra tiến độ và thao tác thư viện qua giao thức MCP.
- **Chẩn đoán môi trường (`doctor`)**: `autoclip-vn doctor` và `GET /api/doctor` kiểm tra Python, FFmpeg/libass, `yt-dlp`, ONNX/models, ổ đĩa và tích hợp.
- **Theo dõi chi phí AI (`GET /api/usage/ai`)**: ghi nhận token, độ trễ và ước tính chi phí USD cho LLM / STT API.
- **Webhooks (`/api/webhooks`)**: gửi sự kiện job hoàn tất/lỗi tới webhook ngoài (có chữ ký HMAC và chặn SSRF).

Mọi kết quả phân tích, cắt cảnh/mặt, lời và khối video được cache theo nội dung trong `work/.store` (tự động nhập cache cũ `work/<id>/index.json` nếu có).

## Giới hạn hiện tại

- Nhận lời bằng Whisper trên giọng hát có độ chính xác thấp; ưu tiên phụ đề YouTube hoặc `.srt`/`.vtt` tải lên nếu có.
- Phát hiện điệp khúc là heuristic (ma trận tự tương đồng); sẽ thay bằng SongFormer / beat_this.
- Bám mặt mượt theo keyframe nội suy (`Crop.keys`) và hỗ trợ chia đôi màn hình 2 diễn giả (`split`), tuy nhiên video chuyển động quá nhanh hoặc nhiều hơn 2 người vẫn rơi về chế độ khung rộng (`multi`).
- Bản quyền: clip từ MV chính thức có thể bị Content ID; hãy dùng nguồn bạn có quyền.

Font Be Vietnam Pro: SIL Open Font License (`assets/fonts/OFL.txt`).
