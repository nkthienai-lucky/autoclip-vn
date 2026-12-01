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
