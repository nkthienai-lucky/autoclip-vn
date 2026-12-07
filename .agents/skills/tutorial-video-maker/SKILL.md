---
name: tutorial-video-maker
description: Use when creating, updating, or regenerating the AutoClip-VN product tutorial video (MP4 with Vietnamese TTS, live Studio screenshots, feature showcases, SRT, and YouTube chapters) for a new release or UI/feature change.
---

# AutoClip-VN Tutorial Video Maker

Quy trình chuẩn tái lập để dựng lại video hướng dẫn sử dụng hoàn chỉnh (Full HD 1080p MP4, lồng tiếng Việt `edge-tts`, phụ đề burn-in font `Be Vietnam Pro`, `.srt`, `chapters.txt` và `docs/tutorial-script.md`) mỗi khi sản phẩm ra phiên bản mới hoặc thêm tính năng lớn.

**Tài nguyên sẵn có trong repo:**
- Chụp Studio UI qua Chromium CDP: `scripts/tutorial/capture_ui.py`
- Render 26 phân cảnh + TTS + FFmpeg burn-in: `scripts/tutorial/build_tutorial.py`
- Ảnh thành phẩm 9:16 mẫu: `scripts/tutorial/assets/*.jpg`
- Kịch bản chuẩn hiện hành: `docs/tutorial-script.md`

---

## Pha 1 — Audit sản phẩm trước khi chạm kịch bản

Đừng viết kịch bản theo trí nhớ. Kiểm tra trực tiếp trạng thái thực tế của repo & bản phát hành:

1. **Đủ toàn bộ kiểu dựng video (`concepts`)**:
   ```bash
   python -c "from autoclip_vn.concepts import registry; [print(c.kind, '|', c.title, '|', c.description) for c in registry.all_concepts()]"
   ```
2. **Đủ dung lượng bộ cài thật trên GitHub Release**:
   ```bash
   gh release view vX.Y.Z --json assets --jq '.assets[] | {name, mb: ((.size/1048576*10|round)/10)}'
   ```
3. **Tính năng Studio & CLI mới**: đối chiếu `autoclip_vn/studio/static/index.html`, `autoclip_vn/cli.py` và `README.md` (ví dụ Add-ons, Doctor, Brand Kit, AI Usage, Remote GPU, OAuth 1-Click, Telegram Bot, MCP Server, Webhooks).

---

## Pha 2 — Cấu trúc 10 chương bắt buộc (~9–11 phút)

Luôn trình bày **đủ 8 tính năng & thành phẩm của sản phẩm ngay đầu video** trước khi đi sâu vào từng bước cài đặt:

1. **Giới thiệu phiên bản & Tổng quan 6 Tab Studio**
2. **Trọn bộ tính năng & Thành phẩm thật (`showcase_music`, `showcase_vocal`, `showcase_viral`, `ui_settings_remote_gpu`)**: đủ 8 kiểu dựng (`chorus`, `single`, `lyricvideo`, `notcao`, `compare`, `toppeaks`, `viral_clips` 1-N + Split-Screen, `analyze`), hậu kỳ 4 tỉ lệ/QA và Remote GPU (Kaggle/Modal/Colab/VPS).
3. **Cài đặt Native & Chọn gói**: `.exe` Wizard / `.zip` / `.dmg` / `.tar.gz`, chọn **Lite vs Full vs Custom**, SmartScreen, và Add-ons Manager.
4. **Kiểm tra hệ thống 1-Click (Doctor)**: 10 hạng mục (`libass`, NVENC, `yt-dlp`, ONNX, đĩa trống) + nút Sao chép báo cáo.
5. **Lấy Key Free, Chọn Model chính hãng & Thống kê AI**: Google AI Studio (`AIza...`), Groq Free (`gsk_...` ~2h/ngày), chọn từ dropdown, thẻ AI Usage `7d/30d` (`Free Tier = $0`).
6. **Brand Kit & 8 Kiểu phụ đề Viral**: Hormozi, MrBeast Pop, Box Highlight, Podcast Clean, Minimal Cinema, Karaoke Neon, Modern, Classic + Live Preview 9:16.
7. **Quy trình dựng thực chiến 4 Tab**: Tìm nguồn → Tạo mới (kèm `.srt`/`.vtt`, Viral 1-N, Split-Screen) → Hàng đợi + Modal duyệt ứng viên → Thư viện + Timeline Editor đa tỉ lệ (`9:16`, `4:5`, `1:1`, `16:9`).
8. **OAuth Google 1-Click, Telegram Bot 2 chiều & Đăng bài YouTube/ZIP**: `category_id`, `privacy_status`, Sheets & Scheduler.
9. **Tự động hóa nâng cao**: `autoclip-vn mcp` (10 tools / 3 resources) & Webhooks HMAC-SHA256 (`n8n` / `Make.com`).
10. **Tổng kết Combo 0 đồng**.

---

## Pha 3 — Chụp ảnh giao diện Studio thật (1600×900)

Chạy server Studio cô lập trên thư mục tạm và chụp qua headless Chromium CDP:

```bash
python scripts/tutorial/capture_ui.py --out-dir work/tutorial/ui_shots
```

**Bắt buộc kiểm tra khi sửa/thêm cảnh chụp UI:**
- Mọi thao tác cuộn tới card phải **bù chiều cao sticky topbar (`pad >= 74px`)** qua `scroll_to(selector, pad=74)` để không cắt mất tiêu đề card.
- Với **Modal tải bất đồng bộ** (`openCandidatesModal`, `openDoctorModal`), phải **poll DOM chờ nội dung thật hiện ra** trước khi `captureScreenshot` (không dựa vào `sleep` cố định).
- Sau khi chụp xong, mở các ảnh chính bằng `read_file` để kiểm tra bố cục và ghi đúng tọa độ `Callout(x, y, w, h, ...)`.

---

## Pha 4 — Kiểm tra khung hình trước khi render & lồng tiếng TTS

1. **Luôn chạy thử `--frames-only` trước khi chạy TTS + FFmpeg**:
   ```bash
   python scripts/tutorial/build_tutorial.py --frames-only --shots-dir work/tutorial/ui_shots
   ```
   Mở vài frame nghi ngờ (`work/tutorial/frames/frame_*.png`) bằng `read_file` để kiểm tra:
   - Nhãn `Callout` không đè lên nhau và không che chữ chính (dùng `label_pos="bottom"` hoặc `label_x=...` để tránh va chạm).
   - Không có glyph bị rỗng hộp.
2. **Quy tắc bắt buộc khi viết text & lời đọc (`narration`)**:
   - **KHÔNG dùng ký tự mũi tên `→`** trong `title`, `chapter_title`, badge hoặc `Callout.label` vì font `Be Vietnam Pro` không có glyph `→` (dùng `-` hoặc `->` thay thế).
   - **Đọc số âm bằng chữ trong `narration`** (ví dụ viết `âm mười sáu LUFS` thay vì `-16 LUFS`) để CLI `edge-tts` không bị lỗi parse hoặc cắt giọng.
   - Cache audio TTS theo **`sc.sid` (`by_sid_<sid>.mp3`)**; chỉ xóa audio của cảnh thực sự đổi `narration` để tránh gọi lại `edge-tts` hàng loạt.

---

## Pha 5 — Render hoàn chỉnh, Visual QA & Bàn giao

1. Chạy dựng video hoàn chỉnh + cập nhật kịch bản + trích sẵn 6 keyframe QA:
   ```bash
   python scripts/tutorial/build_tutorial.py --write-doc-script --qa-frames
   ```
2. Kiểm tra kỹ thuật bằng `ffprobe` (`1920x1080`, `30 fps`, `h264`, `aac 48000 Hz`, thời lượng ~9–12 phút).
3. **BẮT BUỘC mở xem trực tiếp các ảnh trong `work/tutorial/qa_frames/` bằng `read_file`** (đã burn-in phụ đề thật): nếu phát hiện callout lệch hoặc chữ bị che, sửa tọa độ → dựng lại đúng phân cảnh lỗi → kiểm tra lại lần nữa trước khi báo cáo xong.
4. **Vệ sinh Git**: tuyệt đối không commit `work/` hoặc `out/`; chỉ commit thay đổi mã nguồn `scripts/tutorial/`, `.agents/skills/tutorial-video-maker/` và `docs/tutorial-script.md`.
