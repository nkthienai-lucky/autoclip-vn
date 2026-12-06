# Hướng dẫn n8n cho AutoClip-VN (0 đồng, Self-hosted Docker)

Thư mục `integrations/n8n/` gồm 3 workflow JSON import trực tiếp bằng `n8n import:workflow` hoặc từ giao diện n8n (**Workflows → Import from File**):

1. `01-telegram-ai-agent-trigger.json` — Nhận yêu cầu từ Webhook (`POST /webhook/autoclip-intake`) hoặc `Telegram Trigger` (mặc định tắt để local chạy ngay), chuẩn hoá tuỳ chọn theo luật từng concept (`notcao` bỏ `layout`; `lyricvideo` bỏ `brand` và `layout`), ký `HMAC-SHA256` và gọi `POST $env.AUTOCLIP_BASE_URL/api/webhooks/trigger` (`create_job`).
2. `02-job-completed-sheets-notify.json` — Nhận Outbound Webhook (`POST /webhook/autoclip-events`), verify `HMAC-SHA256` trên raw binary buffer (`getBinaryDataBuffer(0, 'data')`, lệch thời gian `<= 300s`, `timingSafeEqual`), **trả HTTP 200 ngay trước** rồi mới ghi Google Sheets và báo Telegram.
3. `03-daily-discover-and-scheduled-publish.json` — Cron 5 phút gọi `publish_due_posts` (cửa sổ idempotency 5 phút, timeout `120000` ms) và Cron 08:00 sáng gọi `discover` lọc top 5 nguồn `pending` gửi về Telegram.

---

## 1. Cấu hình biến môi trường

Sao chép `.env.n8n.example` ở gốc repo thành `.env.n8n`:

```bash
cp .env.n8n.example .env.n8n
```

Các biến quan trọng (tuyệt đối **không** dùng `$vars` trả phí của n8n và **không** truyền `AUTOCLIP_TOKEN` vào container `n8n`):

| Biến | Ý nghĩa |
|---|---|
| `AUTOCLIP_BASE_URL` | Hybrid GPU: `http://host.docker.internal:8765` · Full-Docker: `http://autoclip:8765` |
| `AUTOCLIP_PUBLIC_URL` | (Tuỳ chọn) URL công khai khi mở tunnel/reverse proxy để gắn vào link video |
| `AUTOCLIP_INBOUND_SECRET` | Chuỗi bí mật >= 16 ký tự khớp với `webhook.inbound_secret` trong Studio |
| `AUTOCLIP_WEBHOOK_SECRET` | Signing Secret copy 1 lần khi tạo Outbound Webhook trong Studio → **Cài đặt → Webhooks** |
| `TELEGRAM_ALLOWED_CHAT_IDS` | Danh sách Telegram Chat ID được phép điều khiển bot, phân cách dấu phẩy |
| `AUTOCLIP_INTAKE_KEY` | (Tuỳ chọn) Chuỗi kiểm tra header `X-Intake-Secret` trên `/webhook/autoclip-intake` *(cần khai báo thêm vào `services.n8n.environment` trong `docker-compose.n8n.yml` nếu dùng)* |
| `GOOGLE_SHEETS_URL` / `GOOGLE_SHEETS_ID` | (Tuỳ chọn) Dán nguyên link Google Sheet (`https://docs.google.com/spreadsheets/d/.../edit`) vào `GOOGLE_SHEETS_URL` (workflow tự tách lấy ID) hoặc điền trực tiếp ID vào `GOOGLE_SHEETS_ID` *(đã khai báo sẵn trong `docker-compose.n8n.yml`)* |
| `AUTOCLIP_DISCOVER_TOPIC` | (Tuỳ chọn) Từ khoá mặc định cho cron tìm nguồn 08:00 sáng *(đã khai báo sẵn trong `docker-compose.n8n.yml`)* |

---

## 2. Khởi chạy & Import nhanh

```bash
# 1) Khởi chạy n8n (mặc định Hybrid GPU — autoclip chạy native trên host)
docker compose -f docker-compose.n8n.yml --env-file .env.n8n up -d

# 2) Import cả 3 workflow vào container n8n
for f in integrations/n8n/*.json; do
  docker compose -f docker-compose.n8n.yml cp "$f" n8n:/tmp/wf.json
  docker compose -f docker-compose.n8n.yml exec -T n8n n8n import:workflow --input=/tmp/wf.json
done
```

Sau khi import:
- Mặc định mọi node cần credential ngoài (`Telegram Trigger`, `Phản hồi Telegram`, `Ghi Google Sheets`, `Báo Telegram`, `Telegram Publish Summary`, `Telegram Discover Summary`) đều đặt **`disabled: true`** để bạn có thể **Publish/Activate** cả 3 workflow chạy ngay phần lõi Webhook/HMAC/Cron mà không lỗi thiếu credential.
- Khi muốn dùng thông báo Telegram hoặc Google Sheets: mở `http://127.0.0.1:5678`, gắn **Telegram Bot Credential** / **Google Sheets OAuth2** vào từng node tương ứng rồi bấm **Enable** (bật lại node). Nếu dùng các biến tuỳ chọn (`AUTOCLIP_INTAKE_KEY`, `GOOGLE_SHEETS_ID`, `AUTOCLIP_DISCOVER_TOPIC`), nhớ thêm chúng vào mục `environment:` của service `n8n` trong `docker-compose.n8n.yml` trước khi khởi động lại.
- Bật **Active** cho các workflow cần chạy.
- Trong Studio (`http://127.0.0.1:8765` → **Cài đặt → Webhooks**), tạo Outbound Webhook trỏ về `http://127.0.0.1:5678/webhook/autoclip-events` (Hybrid) hoặc `http://n8n:5678/webhook/autoclip-events` (Full-Docker), copy Signing Secret điền vào `AUTOCLIP_WEBHOOK_SECRET` trong `.env.n8n` và khởi động lại `n8n`:
  ```bash
  docker compose -f docker-compose.n8n.yml --env-file .env.n8n up -d n8n
  ```
- Bấm nút **Gửi thử** trong Studio để kiểm tra `delivered (200)`.

---

## 3. Khi dùng Telegram Trigger thật qua Internet

Telegram bắt buộc webhook phải là **HTTPS công khai**:

```bash
./scripts/tunnel.sh n8n
```

Lấy URL `https://....trycloudflare.com`, cập nhật `WEBHOOK_URL=https://....trycloudflare.com/` trong `.env.n8n`, khởi động lại `n8n`, mở Workflow 1 và bật (**Enable**) node `Telegram Trigger`.
Lưu ý: Telegram chỉ cho **1 webhook / 1 bot**, vì vậy Workflow 3 chỉ dùng node `Telegram: Send Message` (không tạo thêm `Telegram Trigger`).
