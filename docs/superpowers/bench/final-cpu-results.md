# Báo cáo tối ưu CPU & kiểm chứng toàn trình (`autoclip-vn`)

Môi trường đo: Linux, CPU 16 luồng logic (~8 nhân vật lý), 23 GB RAM; mọi phép đo CPU thuần đều chạy với `CUDA_VISIBLE_DEVICES=""`, `device="cpu"`, `encoder="x264"`, `pitch_scan="mix"`, thư mục `AUTOCLIP_DATA`/`work`/`out` tách biệt hoàn toàn theo từng lượt đo. Nguồn đo chính: `work/Youtube_9HUGSN5oB5o/source.mp4` (+ `work/Youtube_8YIujFa7ucI/source.mp4` cho `compare`).

## 1. Các tối ưu CPU đã giữ lại (đo trước/sau & kiểm đối chứng chất lượng)

| Thành phần | Thay đổi | Đo vi mô / Giai đoạn | Kiểm chứng chất lượng |
|---|---|---|---|
| `render.py` (`_stack_bg_filter`) | Làm mờ nền `stack` ở 1/4 độ phân giải (`270×480`, `boxblur=8:3`) rồi phóng `fast_bilinear` | `5.97s -> 2.08s` (**2.88×**) trên clip 8s 1080×1920 | **`PSNR = 47.93 dB`** so với `boxblur=32:3` full-res; `golden_9x16_command.json` cập nhật khớp |
| `render_chunks.py` | Mã hoá song song nhiều khối `libx264` theo ngân sách luồng (`ThreadPoolExecutor`, chia `threads_cap` cho từng worker) | `10_render` của `chorus` (41.2s): **`47.20s -> 19.11s` (2.47×)** | Ghép `concat copy` đúng số khung từng khối (`_packets`), tôn trọng giới hạn luồng |
| `analysis/audio.py` | Nạp nhanh WAV bằng `soundfile.read` + dùng chung một STFT (`S_pow`) & `mel` cho `onset_strength`, `rms`, `mfcc`, giữ nguyên `chroma_cqt` | `analyze_audio`: `3.96s -> 1.70s` (**2.33×**); `2_phan_tich_nhac` trong `chorus`: `10.30s -> 3.75s` (**2.75×**) | Độ lệch cửa sổ điệp khúc **`0.00s`** (`190.91s..230.30s` giống hệt trước tối ưu) |
| `analysis/lyrics.py` | Cache LRU-1 `WhisperModel` chỉ cho CPU (giữ CUDA không cache VRAM), ưu tiên `local_files_only=True`, đọc WAV 16kHz trực tiếp bằng `soundfile.read` | `7_loi_bai_hat` trong `chorus`: **`31.66s -> 7.19s` (4.40×)** | Kết quả lời và dấu thời gian giữ nguyên; fallback `librosa.load` nếu khác định dạng |
| `pitch_panel.py`, `compare_panel.py` | Encode panel trung gian bằng `libx264 -preset ultrafast -crf 16` | `9_ve_panel` của `compare`: `9.82s -> 7.27s` (**1.35×**) | Đạt QA cuối cùng (`qa=True`) |
| `discover/rank.py` (`_near_title_dup`) | Lọc cận trên độ dài & tập ký tự + tái sử dụng `SequenceMatcher.set_seq2` & `quick_ratio()` trước `ratio()` | `rank(500)` trên CPU: **`4351 ms -> 489.01 ms` (~8.9×)** | Toán học tương đương tuyệt đối với `SequenceMatcher.ratio() >= 0.88` |

### Thử nghiệm đã đo và hoàn nguyên vì không đạt đối chứng chất lượng
- **Ép `fastdsp.pyin` + `fastdsp.harmonic` thay `torchcrepe`/`htdemucs` trên CPU khi các gói này đã được cài:** giảm thời gian `notcao` (`73.83s -> 36.07s`) nhưng trên bản trộn đa âm `mix44k.wav` của `Youtube_9HUGSN5oB5o`, `pyin` bị tụt quãng tám chọn `A#3@24.4s` thay vì `F#4@104.2s` (làm `compare` căn sai và trượt `qa=False`). Đã hoàn nguyên về `htdemucs`/`torchcrepe` khi gói được cài, giữ `fastdsp` cho fallback `ImportError` ở bản build nhẹ không có PyTorch.
- **Giảm `batch_size` của `torchcrepe` trên CPU (`256 / 512 / 1024` vs `2048`):** trên đoạn 35s `mix44k.wav`, `BS=256: 2.53s`, `512: 2.01s`, `1024: 2.00s`, **`2048: 1.96s`** — giữ nguyên `batch_size=2048`.

## 2. Kết quả đo tổng thể trước vs sau (CPU thuần)

| Concept / Tác vụ | Trước (`task-714`) | Sau (`task-858` / `task-865`) | QA & LUFS sau tối ưu | Đối chứng nội dung |
|---|---|---|---|---|
| `chorus` (40s stack, Whisper `tiny`) | **106.99s** | **44.21s** (**2.42×**) | `qa=True`, `-14.0 LUFS` | Khớp đoạn `119.68s`, `190.91s` |
| `notcao` (`pitch_scan="mix"`) | **73.83s** | **70.11s** | `qa=True`, `-14.0 LUFS` | Đỉnh giữ nguyên **`F#4@104.2s`** |
| `compare` (A vs B, 30s) | **61.17s** | **65.47s** (trong biên sai số CPU; `panel` `9.82s -> 7.27s`) | `qa=True`, `-13.7 LUFS` | Đỉnh `{'a': 'F#4', 'b': 'E4'}`, lệch `+11.7s` |
| `lyricvideo` (36s, `tiny`) | **23.77s** | **24.95s** (`6_loi_bai_hat` `4.21s -> 2.56s`) | `qa=True`, `-14.0 LUFS` | Khớp đoạn `190.91s..226.53s` |
| `toppeaks` | **40.54s** | **45.11s** | `-14.1 LUFS` (`qa=False` do nền/im đầu ở đỉnh `#1 @9.9s`, giống hệt BEFORE) | Khớp 3 đỉnh `#1 A#4@9.9s, #2 F#4@104.8s, #3 F#4@199.8s` |
| `single` (25s stack) | — | **26.59s** | `qa=True`, `-14.0 LUFS`, `TP=-1.6 dBFS` | Đạt đủ tiêu chuẩn phát hành |
| Timeline `rerender` (sửa caption) | — | **1.42s** | `encoded=0/3`, `audio_cached=True` | Không encode lại khối video |
| Xuất tỉ lệ `4:5` (`1080×1350`) | — | **8.37s** | `qa=True`, `-14.0 LUFS`, `TP=-1.4 dBFS` | Khớp bố cục `4:5` |
| D5 `rank(500)` | 4.351s | **0.521s** (**~8.4×**) | `kept=100` | Thuật toán loại trùng giữ nguyên ngữ nghĩa |
| D6 `export_pack` (`.zip`) | — | `< 0.1s` (`publish_pack_1.zip`) | Đầy đủ `video.mp4`, `caption.txt`, `metadata.json` | Chặn tuyệt đối khi chưa duyệt / thiếu `copyright_ack` |

## 3. Kiểm tra GPU, Studio trực tiếp & rò rỉ bí mật (`task-869`)
- **GPU sanity (`device="auto"`, RTX 5060, 25s `chorus`):** hoàn tất **`31.28s`**, `qa=True`, `-14.2 LUFS`.
- **Live Studio smoke (`127.0.0.1:18765`, `AUTOCLIP_DATA` tạm):** HTTP 200 cho `/`, `/api/concepts`, `/api/settings`, `/api/discover`, `/api/posts`, `/api/stats/summary`, `/api/publish/connectors`; lưu token giả `tok-smoke-secret-987654` tạo `secrets.json` mode **`0600`**, API trả trạng thái che dấu và không rò rỉ trong phản hồi hay file log; `node --check` 2 khối `<script>` của `index.html` pass.
