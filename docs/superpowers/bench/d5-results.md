# Kết quả nghiệm thu D5 — Tìm nguồn video (`discover`)

Ngày đo: 2026-12-03

## 1. Kịch bản nghiệm thu 40 video giả lập (`tests/test_discover_acceptance.py`)
- Tập đầu vào: 40 video giả lập qua `FakeSearcher` phủ đầy đủ trường hợp biên:
  - 27 video nhạc hợp lệ mới (`keep_0..11`, `extra_0..14`),
  - 1 video đã tồn tại trong `db.list_jobs()` (`used99` -> đánh dấu `already_used=true`, `status='rejected'`),
  - 5 video trùng `video_id`, 1 video trùng tiêu đề,
  - Video quá ngắn (`25s`), quá dài (`3600s`), non-music (`reaction`, `full album`), không khả dụng (`available=False`), ít lượt xem (`200 < 1000`),
  - 1 truy vấn trả lỗi `SearchError("rate_limited", "429")` xen kẽ truy vấn thành công.
- Kết quả:
  - Chạy tìm nguồn trả `status='done'`, giữ đúng 28 ứng viên (27 mới + `used99`), báo đúng 1 lỗi bán phần, không tự tạo job trước khi duyệt.
  - Duyệt hàng loạt 3 ứng viên (`service.approve`) tạo 3 job `queued` mới gắn cùng `batch`.
  - Tìm lại cùng chủ đề lọc bỏ hoàn toàn các video đã thấy ở lần trước (`candidates == []`).

## 2. Hiệu năng `rank()` trên CPU (500 ứng viên)
- Trước tối ưu `dedupe()`: `4351 ms` (khởi tạo `difflib.SequenceMatcher` trên mọi cặp $O(N^2)$).
- Sau tối ưu `dedupe()` (`_near_title_dup` dùng cận trên độ dài chính xác + kiểm tra ký tự + tái sử dụng `SequenceMatcher.set_seq2` + `quick_ratio()` trước `ratio()`):
  - **`RANK_500_MS = 489.01 ms`** (`< 1000 ms`, nhanh hơn **~8.9×**, `kept=100`, `rejected=0`).

## 3. Kiểm tra nhanh metadata thực tế (không tải video)
- `YtDlpSearcher(timeout=10.0, retries=0).search("nhac acoustic viet", 2)`:
  - **`LIVE_META_OK count=2 sec=2.23s`** (chỉ trích xuất metadata, không tải media).

## 4. Bộ kiểm thử D5
- `.venv/bin/pytest tests/test_discover_*.py -q --tb=short`: **20 passed in 11.26s**.
- `node --check` trên 2 khối `<script>` của `index.html`: **OK**.
