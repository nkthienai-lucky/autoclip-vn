# autoclip-vn

Từ một link MV / video live (hoặc file cục bộ) → video **9:16 ~50s** theo phong cách kênh âm nhạc - showbiz:
khung thương hiệu viền vàng, thẻ hook giấy kem 5 giây (chữ IN HOA 2 màu), ghép 2 đoạn hay nhất (điệp khúc
đầu + cuối) căn theo câu hát, tiêu đề serif vàng/trắng cho từng phần, lời bài hát serif theo câu, bố cục
`fill` (crop dọc theo mặt) hoặc `stack` (video trên, nền mờ dưới), âm thanh -14 LUFS, ảnh bìa và caption.

## Studio (giao diện web)

```bash
uv run autoclip-vn serve                      # http://127.0.0.1:8765 (chạy local)
AUTOCLIP_TOKEN=matkhau uv run autoclip-vn serve --host 0.0.0.0   # chạy trên server, bắt buộc mã truy cập
```

Tab **Tạo mới** (dán nhiều link một lúc, hoặc tải file lên) → **Hàng đợi** (tiến độ từng giai đoạn, log, huỷ/chạy lại)
→ **Thư viện** (xem video, sửa hook/tiêu đề/lời/caption/thời gian từng đoạn rồi *Render lại*, xuất 1:1 / 4:5 / 16:9)
→ **Cài đặt** (CPU/GPU, bộ mã hoá, LLM và nhận lời qua API ngoài, thương hiệu, mã truy cập).
Dữ liệu ở `data/` (SQLite + settings.json, khoá API được che khi gửi ra giao diện). Bản CPU cho server: `Dockerfile`.

**Chạy CPU thuần:** Cài đặt → Tính toán = *Chỉ CPU*, Quét nốt cao = *Nhanh*. Đo thực tế (bài 9 phút, 16 nhân):
cache lạnh ~2 phút/video cho "Đo nốt cao"; GPU RTX 5060 ~45 giây.

## Cài đặt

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

## Pipeline

| Bước | Module | Công cụ |
|---|---|---|
| Nạp nguồn (+ phụ đề YouTube json3) | `ingest.py` | yt-dlp |
| Beat, downbeat, năng lượng, độ lặp lại | `analysis/audio.py` | librosa |
| Chọn đoạn hay (điệp khúc/cao trào, khớp downbeat) | `select.py` | — |
| Cắt cảnh | `analysis/shots.py` | PySceneDetect |
| Crop 9:16 theo mặt / nền mờ | `analysis/faces.py` | OpenCV YuNet |
| Lời theo từng từ | `analysis/lyrics.py` | phụ đề YouTube → faster-whisper |
| Câu hook, caption, hashtag | `llm.py` | API OpenAI-compatible (có fallback) |
| EditPlan JSON (hợp đồng planner ↔ renderer) | `models.py` | pydantic |
| Sub karaoke ASS | `subtitles.py` | pysubs2 + Be Vietnam Pro |
| Render | `render.py` | ffmpeg filter_complex, loudnorm |
| QA | `qa.py` | blackdetect, silencedetect, ebur128 |

Mọi kết quả phân tích được cache trong `work/<id>/index.json`.

## Giới hạn hiện tại

- Nhận lời bằng Whisper trên giọng hát có độ chính xác thấp; ưu tiên phụ đề YouTube nếu có.
- Phát hiện điệp khúc là heuristic (ma trận tự tương đồng); sẽ thay bằng SongFormer / beat_this.
- Crop tĩnh theo từng shot (chưa bám mặt mượt trong shot).
- Bản quyền: clip từ MV chính thức có thể bị Content ID; hãy dùng nguồn bạn có quyền.

Font Be Vietnam Pro: SIL Open Font License (`assets/fonts/OFL.txt`).
