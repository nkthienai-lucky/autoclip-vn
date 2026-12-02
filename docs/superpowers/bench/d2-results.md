# D2 — kết quả nghiệm thu (thư viện concept)

Môi trường: WSL2, **bản CPU thuần** (venv không có nhóm `gpu`: không torch/demucs/torchcrepe → tách giọng bằng HPSS, đo cao độ bằng librosa.pyin, Whisper int8 CPU). Nguồn: file cục bộ trong `work/` (8YIujFa7ucI, 9HUGSN5oB5o, NYvJ3m0M9r8, ayJY9ieBuEU).

| Concept | Nguồn | Thời gian | QA | LUFS | Ghi chú |
|---|---|---|---|---|---|
| lyricvideo | 8YIuj (có sub) | 75 s (lần 1, chưa có lời), 79 s (Whisper small CPU, 126 từ) | ok | −14,2 | lời tiếng Việt có dấu hiển thị đúng; chữ hơi nhỏ/nhạt |
| lyricvideo | 9HUGS (không sub) | 64 s | ok | — | cảnh báo "không có lời" ở lần chạy trước khi sửa Whisper CPU |
| toppeaks | 8YIuj | 57 s | ok | −13,4 | 3 đỉnh B4/A4/A4, 27,6 s |
| toppeaks | 9HUGS | 44 s | ok | — | |
| compare | 8YIuj vs NYvJ3 (khác bài) | 43 s | **không ok** (2 đoạn im lặng >1,5 s) | −14,5 | tương quan 0,22 → cảnh báo "có thể không cùng bài" đúng thiết kế |
| compare | 9HUGS vs ayJYu (khác bài) | 70 s | — | — | cảnh báo chênh độ dài |

## Lỗi thật tìm thấy khi chạy video thật (đã sửa, commit f726f50)
1. **Nhận lời chết trên bản CPU thuần**: `preload_cuda_libs` gọi `importlib.util.find_spec("nvidia.cublas")` ném `ModuleNotFoundError` khi không có gói `nvidia` → lời bị bỏ qua. Có từ trước D2, ảnh hưởng mọi concept trên server CPU. Đã có test.
2. **Ghi đè thư mục đầu ra** khi hai file cục bộ cùng tên: thêm mã nguồn (fp) vào tên thư mục của concept mới.

## Hạn chế trung thực
- Chưa có hai bản cover **cùng một bài** → `compare` mới kiểm tra kỹ thuật + cảnh báo, chưa kiểm chứng chất lượng căn chỉnh thật. QA fail ở compare là do hai bài khác nhau (đoạn B không có giọng khớp).
- Chạy trên CPU; NVENC/GPU và demucs/torchcrepe chưa được đo cho concept mới.
- `tests/test_engine.py::test_notcao_second_run_uses_cache` phụ thuộc môi trường (pitch_tiny 2 vs 1 khi thiếu torchcrepe); không do D2.
- `render._q` làm hỏng libass khi đường dẫn có dấu nháy đơn (có từ trước, chưa sửa).
- Concept "Hợp âm" chưa làm (chờ người dùng xác nhận theo spec).
