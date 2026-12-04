# Hướng dẫn Make.com Free cho AutoClip-VN

Thư mục `integrations/make/` cung cấp **2 Blueprint JSON** import trực tiếp trên gói **Make.com Free**, không cần module Code JS/Python trả phí và dùng hoàn toàn hàm `sha256(...)` tích hợp sẵn của Make để tương thích 100% chữ ký HMAC của AutoClip-VN.

---

## 1. Giới hạn của gói Make.com Free (cần biết trước khi chạy)

- **Credits:** Tối đa **1.000 credits/tháng** (mỗi lần module chạy tiêu thụ credits — vì vậy luôn dùng **Instant Webhook** và tuyệt đối **không dùng Polling/Schedule** ngắn).
- **Active Scenarios:** Tối đa **2 active scenarios** cùng lúc — 2 Blueprint trong thư mục này được thiết kế vừa khít **2/2**.
- **Lịch chạy tối thiểu:** **15 phút** (nếu tạo scenario hẹn giờ).
- **Giới hạn file & dữ liệu:** Tối đa **5 MB/file**, **512 MB/tháng** băng thông truyền dữ liệu.
- **Lưu trữ log:** Tối đa **7 ngày** execution history.
- **Không có Code module:** Gói Free không có module JS/Python tuỳ chỉnh → Blueprint dùng `builtin:BasicRouter` + hàm built-in `sha256(msg; "hex"; secret; "text")` và `util:SetMultipleVariables`.

---

## 2. Phân biệt Outbound vs Inbound trên Make.com

| Blueprint | Vai trò | Cần mở tunnel không? |
|---|---|---|
| `01-outbound-events-sheets-telegram.blueprint.json` *(Scenario 1/2)* | AutoClip-VN local gọi thẳng ra HTTPS webhook của Make → Make verify HMAC → trả `200` sớm → ghi Sheets & báo Telegram | **Không cần tunnel** |
| `02-inbound-trigger-create-job.blueprint.json` *(Scenario 2/2)* | Form/App ngoài gọi Make → Make ký HMAC → gọi vào `/api/webhooks/trigger` của AutoClip-VN | **Có** — chạy `./scripts/tunnel.sh autoclip` (bắt buộc bật `AUTOCLIP_TOKEN` + `AUTOCLIP_INBOUND_SECRET`) |

---

## 3. Hướng dẫn 3 phút Import Blueprint trên `make.com`

### Bước 1: Tạo Scenario & Import Blueprint
1. Đăng nhập [make.com](https://www.make.com) → **Scenarios → Create a new scenario**.
2. Ở thanh công cụ dưới cùng, bấm nút **`...` (More) → Import Blueprint**.
3. Chọn file `integrations/make/01-outbound-events-sheets-telegram.blueprint.json` → bấm **Save**.

### Bước 2: Cấu hình Scenario 1 (Outbound Events — không cần tunnel)
1. Bấm vào module đầu tiên (`Webhooks → Custom webhook`) → bấm **Add** để tạo webhook mới → mở **Show advanced settings** và bật:
   - **Get request headers:** `Yes`
   - **JSON pass-through:** `Yes` *(bắt buộc để giữ nguyên raw JSON string tại `1.value` khi verify HMAC)*
2. Copy URL webhook dạng `https://hook.eu2.make.com/...`.
3. Mở AutoClip Studio → **Cài đặt → Webhooks**, tạo Outbound Webhook chọn nền tảng **Make.com**, dán URL trên và copy **Signing Secret** (hiện 1 lần).
4. Trong Make, mở module 3 (`Set multiple variables` — tính `expected_sig`) và thay `<REPLACE_WITH_AUTOCLIP_WEBHOOK_SECRET>` bằng Signing Secret vừa copy.
5. Gắn kết nối **Google Sheets** (chọn Spreadsheet/Sheet) và **Telegram Bot** (`chatId`), bật **Scheduling: ON (Immediately as data arrives)**.
6. Quay lại AutoClip Studio bấm **Gửi thử** để xác nhận `delivered (200)`.

### Bước 3: Cấu hình Scenario 2 (Inbound Trigger — khi cần gọi từ xa vào máy)
1. Bật xác thực trước khi mở tunnel (`AUTOCLIP_TOKEN` và `AUTOCLIP_INBOUND_SECRET >= 16 ký tự`), sau đó chạy:
   ```bash
   ./scripts/tunnel.sh autoclip
   ```
2. Sau khi `cloudflared` in ra URL `https://<subdomain>.trycloudflare.com`, **bắt buộc** đặt biến môi trường cho phép chính xác domain đó và khởi động lại Studio để `guard()` không trả về `403 Host không hợp lệ` *(lưu ý: mọi ký tự đại diện `*` trong `AUTOCLIP_ALLOW_HOSTS` đều bị loại bỏ nên phải ghi host cụ thể)*:
   ```bash
   AUTOCLIP_ALLOW_HOSTS=<subdomain>.trycloudflare.com,localhost,127.0.0.1 autoclip-vn serve
   ```
3. Import `integrations/make/02-inbound-trigger-create-job.blueprint.json`.
4. Tạo Custom Webhook cho module 1, thay `<REPLACE_WITH_AUTOCLIP_INBOUND_SECRET>` trong module 4 bằng `webhook.inbound_secret` của Studio, và thay `<REPLACE_WITH_CLOUDFLARED_TUNNEL_HOST>` trong module 5 bằng chính xác domain `<subdomain>.trycloudflare.com` vừa mở.
5. Bật **Scheduling: ON** và thử gửi `POST` JSON `{"kind": "chorus", "source_url": "ytsearch1:nhac tre"}` vào webhook của Make để kiểm tra job mới được tạo kèm `idempotency_key`.
