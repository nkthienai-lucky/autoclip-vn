# Hướng dẫn Cấu hình API ngoài & Remote GPU (Kaggle / Modal / Colab / Server)

Tất cả API model ngoài và GPU từ xa đều có thể **thêm, sửa, kiểm tra kết nối trực tiếp ngay trong giao diện Web Studio (`Tab Cài đặt`)**, không cần sửa code hay cấu hình file `.env` thủ công.

---

## 1. Mọi thiết lập đều nằm ngay trong **Studio → Cài đặt**

Mở `http://127.0.0.1:8765` → tab **Cài đặt**, bạn sẽ thấy đầy đủ các mục:

| Mục trong Cài đặt | Chức năng | Nơi lưu & Bảo mật |
|---|---|---|
| **Thiết bị & hiệu năng** | Chọn `auto / cpu / cuda`, bộ mã hoá `nvenc / x264`, quét cao độ `vocals / mix`, luồng CPU | `data/settings.json` |
| **Trợ lý AI viết tiêu đề & dịch (LLM)** | Địa chỉ API chuẩn OpenAI (`OpenAI`, `Gemini`, `OpenRouter`, `Ollama`…), API Key, tên model + nút **Lưu & thử kết nối** | `data/settings.json` (API Key bị che khi gửi ra UI) |
| **Nhận diện lời bài hát (STT)** | Chạy tại máy/Remote Worker (`faster-whisper`) hoặc gọi API `/audio/transcriptions` bên ngoài + nút **Lưu & thử kết nối** | `data/settings.json` |
| **Lồng tiếng AI (TTS)** | `espeak-ng`, `Piper`, hoặc API `/audio/speech` bên ngoài + nút **Lưu & nghe thử** | `data/settings.json` |
| **Tăng tốc GPU / TPU từ xa** | Lưu nhiều tài khoản **Kaggle / Modal / Colab / Server**, bấm chuyển hoặc khởi động/deploy 1-click | `data/remote_gpu.json` (mode `0600`, ẩn token/key) |
| **Kết nối đăng bài (Tab Đăng & Lịch)** | OAuth Client ID / Secret / Refresh Token cho YouTube Shorts / TikTok | `data/secrets.json` (mode `0600`) |

> **Lưu ý về `.env`:** File `.env` chỉ là tuỳ chọn dự phòng (khởi tạo giá trị mặc định cho `LLM_*` hoặc đặt `AUTOCLIP_TOKEN` khi chạy CLI/Docker). Nếu đã lưu trong Studio UI, Studio ưu tiên dùng cấu hình bạn đã lưu trong `data/`.

---

## 2. So sánh nhanh các nền tảng Remote GPU

| Nền tảng | Chi phí / Quota miễn phí | Kết nối / Tunnel | Thời gian khởi động | Cơ chế chống tốn quota |
|---|---|---|---|---|
| **Kaggle GPU (`T4 ×2`)** | ~30 giờ/tuần (reset 00:00 Thứ Bảy UTC) | Tự tạo HTTPS tunnel (`Pinggy` / `Serveo` / `Cloudflared`), bấm 1-click từ Studio | ~60–120s (cài 2-pass + cache `.venv` trong phiên) | Tự ngắt sau **15 / 20 / 30 / tuỳ chỉnh** phút rảnh (`5–180p` hoặc `0`) |
| **Kaggle TPU (`TPU VM v5e-8`)** | ~20 giờ/tuần (**quota riêng**, không trừ GPU) | Giống Kaggle GPU | ~60–120s | Dùng ONNX đa luồng trên vCPU khi tài khoản hết quota GPU |
| **Modal Serverless (`T4 / L4 / A10G / L40S`)** | Gói Starter tặng **`$30/tháng`** miễn phí (T4 ~55h, L4 ~40h) | **Endpoint HTTPS riêng (`*.modal.run`)**, không cần SSH/Pinggy tunnel | Build lần đầu ~1–3 phút; các lần sau khi ngủ **~15–30s** | Tự ngủ (**scale-to-zero về `$0`**) sau `1–20p` rảnh (khuyên dùng `5p`) |
| **Google Colab / VPS GPU riêng** | Tuỳ máy / Colab Free | `autoclip-vn gpu-worker --tunnel` hoặc reverse proxy HTTPS | Ngay lập tức nếu worker đang bật | `--idle-minutes 15` |

---

## 3. Hướng dẫn kết nối **Modal Serverless GPU** từng bước

Modal phù hợp nhất khi bạn muốn dùng GPU mạnh (`L4`, `A10G`, `L40S`) **chỉ trả credit lúc đang xử lý**, không lo mất kết nối tunnel giữa chừng và không phải nhớ tắt thủ công (tự scale về `$0`).

### Cách A — Deploy 1-click ngay trong Studio (khuyên dùng)

1. **Tạo tài khoản Modal:** Đăng ký tại [modal.com](https://modal.com) (gói Starter miễn phí có `$30/tháng` credit).
2. **Lấy Modal API Token:**
   - Trên web Modal: vào **Settings → API Tokens → New Token** để lấy cặp **Token ID (`ak-...`)** và **Token Secret (`as-...`)**.
   - Hoặc cài CLI và chạy `modal token new` — token sẽ lưu tại `~/.modal.toml`.
3. **Cài gói `modal` ngay trong Studio (1-click)** *(hoặc cài tay 1 lần trên máy chạy Studio)*:
   - Nếu máy chưa có `modal` SDK, ngay trong bảng cấu hình **Modal Serverless** sẽ hiện nút **Cài Modal SDK ngay** — bấm để Studio tự cài `modal>=1.0`.
   - Hoặc cài qua terminal:
     ```bash
     uv pip install -e ".[modal]"
     # Hoặc nếu đang dùng .venv sẵn:
     uv pip install --python .venv/bin/python "modal>=1.0"
     ```
4. **Cấu hình, kiểm tra & Deploy ngay trong Studio:**
   - Mở **Studio → Cài đặt → Tăng tốc GPU / TPU từ xa**.
   - Ở mục **Nền tảng GPU**, chọn **Modal Serverless (T4 / L4 / A10G / L40S)** (hướng dẫn lấy token hiện sẵn ngay phía trên ô nhập).
   - Đặt tên gợi nhớ (vd: `Modal L4 Chính`).
   - Dán **Token ID (`ak-...`)** + **Token Secret (`as-...`)** *(mẹo: dán thẳng toàn bộ nội dung file `~/.modal.toml` hoặc JSON vào ô Token ID, app tự tách ngay cả 2 ô)*.
   - Bấm **Test Token / GPU Modal** để xác thực token ngay, chọn **GPU Modal** (`T4`, `L4`, `A10G` hoặc `L40S`) + mốc **Scale-to-zero khi rảnh** (khuyên dùng `5 phút`, tối đa `20 phút`), rồi bấm **Lưu & Deploy Modal GPU**.
   - Sau khi deploy xong (~1–3 phút lần đầu), Studio tự điền URL `https://...modal.run`, tự sinh `AUTOCLIP_WORKER_TOKEN`, và hiện nút **Test GPU** ngay trên thẻ tài khoản để kiểm tra CUDA / ONNX-GPU bất kỳ lúc nào.

> **Cache model bền vững:** Container Modal tự mount `modal.Volume` tên `autoclip-vn-models` tại `/cache`, nên các model ONNX (`UVR-MDX-NET-Voc_FT.onnx`) và Whisper tải về chỉ tải 1 lần đầu, các lần tỉnh dậy sau khi ngủ không cần tải lại.

### Cách B — Deploy thủ công bằng CLI (máy Studio không cần cài `modal`)

1. Bấm **Tải Script Modal** trong Studio (hoặc dùng file [`notebooks/modal_gpu_worker.py`](../notebooks/modal_gpu_worker.py)).
2. Trên máy có cài `modal` CLI:
   ```bash
   pip install "modal>=1.0"
   modal token new
   AUTOCLIP_WORKER_TOKEN="dat-mat-khau-manh" MODAL_GPU=L4 MODAL_IDLE_MIN=5 \
     modal deploy notebooks/modal_gpu_worker.py
   ```
3. Copy URL `https://...modal.run` in ra sau khi deploy + `AUTOCLIP_WORKER_TOKEN` vừa đặt, dán vào form trong Studio (**URL App Modal** + **Bearer Token Worker**) và bấm **Lưu tài khoản**.

---

## 4. Hướng dẫn kết nối **Kaggle GPU / TPU** 1-click & đổi nhiều tài khoản

1. Trên [kaggle.com](https://www.kaggle.com), vào **Settings → API → Create New Token** (hỗ trợ cả token mới `KGAT_...` lẫn file `kaggle.json` truyền thống). Đảm bảo tài khoản Kaggle đã xác minh SĐT để bật GPU/TPU + Internet.
2. Trong **Studio → Cài đặt → Tăng tốc GPU / TPU từ xa**:
   - Chọn **Kaggle (T4 ×2 / TPU VM)**.
   - Điền **Kaggle Username** và dán **`KGAT_...` hoặc toàn bộ JSON `kaggle.json`**.
   - Chọn **GPU T4 ×2** (quota GPU ~30h/tuần) hoặc **TPU VM v5e-8** (quota riêng ~20h/tuần) + mốc **Tự ngắt khi rảnh** (`15p / 20p / 30p / 45p / 60p / 0 / Tuỳ chỉnh`).
   - Bấm **Lưu & Khởi động GPU Kaggle** (`1–3 phút` Kaggle sẽ tự cài môi trường 2-pass, mở tunnel và callback về Studio).
3. Bạn có thể lưu **nhiều tài khoản Kaggle và Modal** cùng lúc; khi một tài khoản hết quota, chỉ cần bấm **Dùng acc này** trên tài khoản khác.

---

## 5. Khắc phục nhanh sự cố thường gặp

- **Modal báo `408 / Timeout` khi bấm `Kiểm tra` lần đầu:** container vừa ngủ về `$0` cần `15–30s` để cold-start; nút `Kiểm tra` với Modal đã đặt timeout `60s`, hoặc bạn bấm thử lại sau vài giây.
- **Studio hiện cảnh báo chưa cài `modal` SDK:** chạy `uv pip install --python .venv/bin/python "modal>=1.0"` rồi khởi động lại Studio (hoặc dùng Cách B deploy sẵn URL rồi dán vào Studio).
- **Kaggle hết quota hoặc báo lỗi giữa lúc render:** Studio tự ghi nhận lỗi (`launch_state="error"`) và tự động rơi về **ONNX CPU cục bộ** để job tiếp tục hoàn thành mà không hỏng dữ liệu.
- **Đổi loại GPU/TPU trên profile đang chạy:** bấm **Lưu tài khoản** rồi bấm **Khởi động lại Kaggle** / **Deploy lại Modal** để áp dụng cấu hình phần cứng mới.
