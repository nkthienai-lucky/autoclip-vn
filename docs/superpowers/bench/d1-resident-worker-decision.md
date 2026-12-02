# D1 Task 10 — Worker GPU thường trú: quyết định

Ngày: 2026-12-02 · Nguồn số liệu: `baseline-2026-12-01.json` (bản gốc `baseline-pre-d1`, GPU RTX 5060 trống, một mẫu mỗi phép đo, nhiễu ~±30%).

## Quy tắc (kế hoạch, Task 10)
Chấp nhận worker thường trú **chỉ khi** (1) tổng thời gian nạp mô hình mỗi job ≥3 s hoặc ≥15% thời gian các bước GPU, **và** (2) tổng VRAM đỉnh của các mô hình giữ nóng ≤60% VRAM trống.

## Số liệu
| mô hình | nạp (s) | VRAM đỉnh đo (MB, 10 s audio) | VRAM lease dùng trong engine (MB) |
|---|---|---|---|
| Demucs htdemucs | 1,46 | 887 | 2500 |
| CREPE tiny | ~0 (nạp trong lần gọi đầu) | 230 | 900 |
| CREPE full | ~0 (nạp trong lần gọi đầu) | 1658 | 900 |
| Whisper medium | 13,7 | 1930 | 2200 |
| YuNet | 0,02 | 93 | CPU |

VRAM trống đo được: ~7,9 GB (khi Ollama không chạy).

## Đánh giá
1. **Điều kiện (1) chỉ đạt cho Whisper**: nạp 13,7 s, nhưng Whisper chỉ chạy khi nguồn không có phụ đề và kết quả chưa cache (đã cache theo đoạn + thiết bị ở Task 7). Demucs nạp 1,5 s và CREPE ~0 s nên tổng nạp mỗi job không đáng kể so với 60–214 s của job (≈1–7%).
2. **Điều kiện (2) không đạt**: giữ nóng Demucs + CREPE full + Whisper tốn 887+1658+1930 ≈ 4,5 GB theo số đo 10 s audio (≈57% VRAM trống), nhưng với đoạn thật và kích thước lease đã dùng (2500+900+2200 = 5,6 GB ≈ 71%) vượt ngưỡng 60%, và còn tranh chỗ với job song song và tiến trình ngoài (Ollama).
3. Worker thường trú làm phức tạp việc huỷ (kill = mất worker) và việc trả context CUDA, trong khi lợi ích chỉ rõ ở trường hợp Whisper chưa cache.

## Quyết định
**Từ chối** worker GPU thường trú cho D1. Ghi lại để xét lại khi: (a) có số đo VRAM đỉnh trên đoạn thật (32–50 s) nhỏ hơn, hoặc (b) Whisper trở thành bước bắt buộc (không còn dựa vào phụ đề YouTube) — khi đó chỉ cần giữ riêng Whisper nóng (≈2 GB), không cần giữ cả ba mô hình.

Việc `torch.cuda.empty_cache()` sau mỗi bước GPU (Task 7, vòng 2) đã giải quyết vấn đề VRAM bị tính nhầm là "bên ngoài", nên không cần worker thường trú vì lý do đó.
