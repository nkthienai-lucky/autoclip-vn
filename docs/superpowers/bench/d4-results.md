# D4 — Kết quả nghiệm thu (Âm thanh và nội dung)

Ngày đo: 2026-12-03 · Nhánh: `main` (CPU-only: `CUDA_VISIBLE_DEVICES=""`, `device="cpu"`, `encoder="x264"`).
Ghi chú môi trường: TTS dùng stub WAV 2,2 s và dịch phụ đề dùng stub LLM (mạng/API ngoài và `espeak-ng` chưa cài trên máy đo); nhạc nền là 3 track tổng hợp CC0-1.0 trong thư mục tạm kèm manifest `.license.json`.

## 1. Loudness hai lượt (`audio_final`) và true peak trên 3 nguồn thật

Chạy `chorus` (`duration=20s, segments=1`) ở 3 cấu hình: `off` (mặc định), `music` (nhạc nền có giấy phép + ducking), `all` (nhạc + lồng tiếng AI + dịch `en,ja` + `burn_lang=en`):

| Nguồn | Cấu hình | Tổng thời gian (s) | `audio_final` (s) | LUFS | True peak (dBFS) | QA audio | Ghi chú |
|---|---|---|---|---|---|---|---|
| `Youtube_9HUGSN5oB5o` | `off` | 34,28 | 2,21 | −14,0 | −1,4 | Đạt | |
| `Youtube_9HUGSN5oB5o` | `music` | 4,18 | 2,72 | −14,0 | −1,5 | Đạt | Tái dùng cache video |
| `Youtube_9HUGSN5oB5o` | `all` | 4,37 | 2,83 | −14,0 | −1,4 | Đạt | Có `music` + `disclosure` |
| `Youtube_8YIujFa7ucI` | `off` | 34,35 | 1,52 | −13,9 | −7,3 | Đạt | |
| `Youtube_8YIujFa7ucI` | `music` | 3,35 | 1,96 | −13,9 | −7,1 | Đạt | |
| `Youtube_8YIujFa7ucI` | `all` | 3,48 | 2,03 | −14,0 | −6,7 | Đạt | |
| `Youtube_ayJY9ieBuEU` | `off` | 35,02 | 1,73 | −13,9 | −3,6 | Đạt audio | `"Có 1 đoạn đen"` do MV gốc |
| `Youtube_ayJY9ieBuEU` | `music` | 3,55 | 2,13 | −13,9 | −3,7 | Đạt audio | `"Có 1 đoạn đen"` do MV gốc |
| `Youtube_ayJY9ieBuEU` | `all` | 3,75 | 2,24 | −14,0 | −3,4 | Đạt audio | `"Có 1 đoạn đen"` do MV gốc |

- **Sai số quanh −14,0 LUFS:** tối đa **0,1 LU** (`−14,0…−13,9 LUFS`), đạt chặt ngưỡng ±1 LU.
- **True peak:** `−1,4…−7,3 dBFS` (≤ −1,0 dBFS trên 9/9 lần chạy).
- **Thời gian `audio_final` trên CPU:** `1,52–2,83 s` (mục tiêu < 8 s).

## 2. Đo ducking và kiểm tra Review Focus

| Trường hợp Review Focus | Cách kiểm | Kết quả |
|---|---|---|
| Ducking nhạc nền theo giọng | `test_music_mix.py::test_music_ducks_under_voice` (bandpass 1100 Hz) | **ĐẠT** (giảm ≥ 8 dB khi có giọng) |
| Ducking giọng gốc dưới TTS | `test_tts.py::test_voice_mix_ducks_original` (bandpass 300 Hz) | **ĐẠT** (sửa lỗi `sidechaincompress` cắt sớm ở EOF bằng `apad,atrim`) |
| Thư mục nhạc rỗng / thiếu giấy phép / symlink ngoài | `test_musiclib.py` + `test_music_mix.py` + `test_d4_options.py` | **ĐẠT** (từ chối sạch, cảnh báo rõ, job vẫn `ok`) |
| Nhạc ngắn hơn clip / dài hơn clip / +0 dBFS | `test_music_mix.py` | **ĐẠT** (lặp `acrossfade`, fade-out cuối, `alimiter` giữ TP ≤ −1,0) |
| TTS lỗi / rỗng / không cài | `test_tts.py` + `test_d4_options.py` | **ĐẠT** (fallback rồi bỏ qua, không ghi `AI_VOICE_NOTE`) |
| LLM dịch thiếu dòng / đảo dòng / JSON rác | `test_subtrans.py` | **ĐẠT** (retry → từng dòng → partial/skipped; `start/end` khớp 100%) |
| Phụ đề RTL (`ar`) / CJK (`ja`) / Thái (`th`) | `test_subtrans.py` | **ĐẠT** (giữ thứ tự logic cho RTL, kiểm `fc-list` có fallback an toàn) |
| Chống rò khoá bí mật | `grep` trên `out/` & `data/` sau chạy nghiệm thu + `test_tts.py` | **ĐẠT** (`0` file rò `sk-TEST-D4-SECRET` / `sk-TTS-D4-SECRET`) |

## 3. Ghi chú & hạn chế đã biết
- Chất lượng giọng TTS tiếng Việt phụ thuộc nhà cung cấp người dùng cấu hình (OpenAI-compatible / Piper); máy đo chưa cài `espeak-ng` hay model Piper tiếng Việt.
- Nhạc nền chỉ lấy từ thư mục người dùng tự cung cấp và bắt buộc có manifest giấy phép; người dùng tự chịu trách nhiệm về bản quyền nhạc gốc / Content ID.
