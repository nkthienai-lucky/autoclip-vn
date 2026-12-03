# Autoclip — thiết kế nâng cấp toàn hệ thống

Ngày: 2026-12-01 · Trạng thái: chờ duyệt · Người dùng: một người dùng riêng, chạy local và server.

## 1. Ý định và lý do

Autoclip hiện là một MVP chạy được: nhận link/file nhạc, tự cắt, dựng video dọc 9:16, có giao diện web với hàng đợi,
thư viện, chỉnh sửa và cài đặt (đã đo và chạy thật). Người dùng muốn nâng nó thành **công cụ dựng video âm nhạc
đầy đủ chức năng**: nhiều dạng nội dung, chỉnh timeline, âm thanh/lồng tiếng, tự tìm nguồn, đăng và lên lịch,
thống kê, và chạy **song song nhiều tác vụ** để tận dụng hết phần cứng. Rust chỉ dùng **ở chỗ đo được là nhanh hơn**.

Lý do kỹ thuật của hướng này (từ số đo thật): thời gian nằm ở ffmpeg và mô hình ML, không nằm ở Python;
các bước độc lập hiện chạy nối đuôi và hàng đợi mặc định chỉ chạy một job. Lợi ích lớn nhất đến từ lập lịch song
song, cache và dùng lại kết quả, không phải từ viết lại ngôn ngữ.

## 2. Mục tiêu, không mục tiêu, phản mục tiêu

**Mục tiêu**
- G1. Lõi pipeline dạng đồ thị bước (DAG), có cache theo bước, chạy nhiều job và nhiều bước song song, lập lịch theo tài nguyên (VRAM, CPU, mạng).
- G2. Thư viện concept mới: so sánh hai giọng, top cao trào, lyric video, hiển thị hợp âm (ngoài 3 concept đang có).
- G3. Trình chỉnh timeline kéo thả cho mọi concept dựng bằng EditPlan; xuất nhiều tỉ lệ khung.
- G4. Âm thanh và nội dung: nhạc nền có ducking, lồng tiếng AI, dịch sub đa ngôn ngữ.
- G5. Tìm nguồn tự động: theo chủ đề, playlist, cả kênh; lọc và loại trùng.
- G6. Đăng bài, lên lịch, thống kê hiệu quả sau đăng và đưa kết quả quay lại để chọn nguồn/concept.
- G7. Chạy được cả máy local có GPU (RTX 5060 8GB, 16 nhân, 23GB RAM) và server CPU/GPU, dùng API ngoài (LLM, nhận lời, TTS) thay cho mô hình local khi cấu hình.

**Không mục tiêu**
- Không làm đa người dùng/tài khoản/thanh toán (dùng riêng).
- Không viết lại toàn bộ sang Rust.
- Không làm trình dựng video tổng quát kiểu Premiere; timeline chỉ chỉnh những thứ EditPlan biểu diễn được.
- Không huấn luyện mô hình mới.

**Phản mục tiêu (coi là thất bại dù chạy được)**
- Chậm hơn hoặc kém ổn định hơn bản hiện tại vì thêm tầng trừu tượng.
- Tranh VRAM làm hai job cùng chết (OOM) thay vì xếp hàng.
- Dùng Rust cho chỗ không đo được lợi ích, hoặc không giữ được bản Python dự phòng.
- Tự đăng nội dung vi phạm bản quyền mà không có cảnh báo/chốt duyệt của người dùng.

## 3. Ràng buộc

- Phần cứng đích: 1 GPU 8GB VRAM, 16 nhân, 23GB RAM; server có thể chỉ có CPU.
- Python 3.12 + uv, ffmpeg 8 (NVENC, libass); torch 2.8.0+cu128. Mã hiện tại: `autoclip_vn/` (pipeline, highnote, render, studio).
- Giấy phép: ưu tiên MIT/Apache/OFL; mô hình không thương mại (ImageBind, ChunkFormer, madmom, InsightFace) không dùng; SongFormer chưa rõ giấy phép nên cần kiểm trước khi dùng.
- Khoá API chỉ lưu trong `data/settings.json` (quyền 600), không bao giờ gửi ra giao diện.
- Bản quyền/Content ID: clip từ MV chính thức có rủi ro; app phải hiện cảnh báo và không tự đăng khi chưa được duyệt.
- Kênh mục tiêu là tiếng Việt, nội dung âm nhạc/showbiz.

## 4. Các cách đã cân nhắc

| | Cách | Kết luận |
|---|---|---|
| **A (chọn)** | Giữ Python; thêm bộ lập lịch biết tài nguyên; Rust (PyO3/maturin) chỉ cắm vào điểm nóng sau khi đo | Ít rủi ro, giữ code đang chạy, có đủ chức năng sớm |
| B | Viết lại lõi bằng Rust (axum, tokio, ONNX), Python chỉ làm mô hình | Mất nhiều tuần, thời gian mỗi video gần như không đổi |
| C | Nhiều worker rời nối bằng Redis | Quá phức tạp cho một người dùng |

Người dùng chọn A.

## 5. Kiến trúc lõi (dự án 1)

### 5.1 Mô hình bước và artifact
- Một **Stage** khai báo: tên, đầu vào (artifact + tham số), đầu ra (artifact), **yêu cầu tài nguyên** (`gpu_mb`, `cpu_threads`, `net`, `ram_mb`), phiên bản mã.
- **Artifact** lưu theo nội dung trong `work/<source_id>/<stage>/<key>/`; `key = hash(đầu vào + tham số + phiên bản bước)`. Chạy lại cùng đầu vào thì dùng lại, đổi tham số thì chỉ chạy lại các bước phụ thuộc.
- Phân tích theo nguồn (tải, beat, cắt cảnh, mặt, tách giọng, cao độ, lời) **dùng chung cho mọi concept và mọi job** trên cùng nguồn.
- Ghi artifact **nguyên tử** (file tạm rồi rename + dấu commit) để huỷ/crash không để lại file hỏng; kho hiện tại ghi trực tiếp và tin 'tồn tại là dùng'.
- Định danh nguồn bằng **vân tay nội dung** (hiện cùng một video ingest hai lần ra hai id khác nhau); đường dẫn trong `index.json` chuẩn hoá về tuyệt đối khi nhập.
- Chuyển đổi: `index.json`, `vocals.wav`, `pitch_*.npz` hiện có được nhập bằng cách tin tên file (khoá nội dung không tái dựng được cho dữ liệu cũ); shots/mặt/lời hiện chưa cache nên sẽ tính lại một lần.

### 5.2 Bộ lập lịch
- Mỗi bước xin tài nguyên; bộ lập lịch cấp theo ngân sách: VRAM, nhân CPU, kết nối mạng, số phiên NVENC. **VRAM đọc động qua NVML**, không dùng con số cố định: máy này có thể đang bị tiến trình ngoài (Ollama đo được ~7,8GB/8GB) chiếm chỗ; khi GPU không đủ chỗ, bước tự rơi về CPU hoặc xếp hàng. Mỗi tiến trình CUDA tốn thêm ~300–500MB cho context, tính vào `gpu_mb`.
- Nhiều job và nhiều bước chạy **cùng lúc** nếu vừa ngân sách; không vừa thì xếp hàng (không OOM). Có ưu tiên job và gộp (single-flight) khi hai job cần cùng một artifact.
- Hủy job dừng cả cây tiến trình; bước lỗi thử lại có giới hạn; tiến độ phát ra qua SSE (thay cho polling).
- **Đơn vị thực thi:** bước nhẹ/ffmpeg chạy trong subprocess riêng (huỷ bằng kill như hiện tại). Chỉ bước dùng mô hình GPU nặng có thể chạy trong **worker thường trú**; huỷ job trên worker là huỷ hợp tác ở ranh giới đoạn, quá hạn thì kill và khởi động lại worker. Worker thoát hẳn khi rảnh để trả lại context CUDA (empty_cache không trả được). Có giữ worker thường trú hay không do số đo ở bước đầu D1 quyết định (nạp lại mô hình tốn bao nhiêu so với giữ VRAM).
- Chế độ CPU: tự giảm (CREPE tiny, quét bản trộn trước, tách giọng theo đoạn) như đã cài; chia render theo đoạn song song rồi ghép.

### 5.3 DAG mỗi concept (rút gọn)
`tải → [phân tích nhạc ∥ (tách giọng→cao độ)] → chọn đoạn → [cắt cảnh+mặt ∥ lời ∥ vẽ panel] → viết chữ (LLM) → sub → render → QA`.
Trong code hiện tại cắt cảnh, mặt và lời **phụ thuộc đoạn đã chọn** (chạy cả bài đắt hơn cả job: ~0,43 s/s), nên chỉ song song hoá được sau bước chọn đoạn. Kết quả cắt cảnh/mặt/lời được **cache theo khoảng thời gian** của đoạn. Render dùng một lần ffmpeg (hoặc theo đoạn rồi nối khi CPU).

### 5.4 Quy tắc dùng Rust
Chỉ nhận một thành phần Rust khi **cả hai** đúng: (1) bước đó chiếm ≥5% tổng thời gian hoặc nằm trên đường găng; (2) bản Rust nhanh ≥2× trên bộ đo chuẩn.
Mỗi thành phần: crate `autoclip_core` (PyO3/maturin), **giữ bản Python làm dự phòng**, test tương đương (parity) giữa hai bản.
Kết quả đo sơ bộ (audit, dữ liệu tổng hợp): **vẽ panel** (6,6–7,5s ≈ 13–17% concept Đo nốt cao) đạt ngưỡng 5%, trần tăng tốc ~2,8× (sàn x264 2,8s) nên sát ngưỡng 2×; phương án Python ngang bằng là vẽ đa tiến trình hoặc đưa ra khỏi đường găng — phải đưa vào bộ đo cùng Rust. **Histogram cắt cảnh** chỉ 3–5% và bị chặn bởi giải mã (không đạt), **median_smooth/sustained_notes** <2% (numpy là đủ), **lập lịch/IO** chưa có bằng chứng. Ứng viên đáng xem hơn Rust: một lượt giải mã dùng chung cho cắt cảnh + lấy mẫu mặt (mặt chiếm phần lớn 9–22s). Đo lại sau D1 vì khi panel ra khỏi đường găng điều kiện (1) đổi.

### 5.5 Dữ liệu
- SQLite `data/studio.db` mở rộng: bảng `runs` (job → các bước), `artifacts`, `sources`, `posts` (dự án 6). Di trú từ bảng `jobs` hiện tại, không mất lịch sử.
- Chỉ giao diện web là client của API; **CLI gọi thẳng thư viện pipeline**, nên CLI phải chuyển sang dùng cùng engine/lập lịch (không qua HTTP) để không vượt mặt scheduler. API đổi cùng lúc với giao diện, không giữ lớp tương thích cũ; dữ liệu `jobs` được di trú. SQLite bật WAL + busy_timeout vì sẽ nhiều tiến trình ghi; SSE chạy qua cookie đăng nhập (EventSource không gửi được header). Thêm SSE và endpoint tài nguyên (VRAM/CPU đang dùng).

## 6. Các dự án con (làm lần lượt 1→6; mỗi dự án có kế hoạch riêng)

**D1. Lõi song song** (mục 5). Nghiệm thu: bộ đo chuẩn (benchmark) có số liệu trước/sau; 4 job cùng lúc không OOM; hai job cùng nguồn chỉ phân tích một lần; chạy lại sau khi sửa chữ không tính lại phân tích; huỷ không để lại tiến trình mồ côi.

**D2. Thư viện concept.** Cơ chế plug-in: mỗi concept là một DAG + mẫu đồ hoạ + tuỳ chọn khai báo (giao diện tự sinh form). Bốn concept mới:
- *So sánh hai giọng*: hai nguồn cùng bài, hai đồ thị cao độ đối chiếu, nốt cao nhất mỗi người.
- *Top cao trào*: xếp hạng 3–5 đoạn đỉnh của một nghệ sĩ/bài, có đếm ngược.
- *Lyric video*: lời chạy theo nhạc, nền động theo beat.
- *Hợp âm*: nhận hợp âm và hiện theo thời gian.
Nghiệm thu: mỗi concept ra được video đạt QA trên ít nhất 2 nguồn khác nhau.

**D3. Trình chỉnh timeline + nhiều tỉ lệ.** Timeline trên web: kéo điểm vào/ra, đổi/thêm/xoá đoạn, xem trước nhanh (proxy thấp), sửa sub theo thời gian, hoàn tác/làm lại, lưu bản nháp. Mở rộng chỉnh tay cho concept Đo nốt cao (lưu dữ liệu panel trong artifact). Xuất 9:16, 1:1, 4:5, 16:9 có bố cục riêng (không chỉ nền mờ). Nghiệm thu: render lại chỉ chạy bước bị ảnh hưởng; xem trước tức thì chỉ cho phần lớp phủ/chữ trên proxy thấp trong trình duyệt (render ffmpeg đầy đủ mất 10–55s nên **không** hứa < 3s cho bản render thật).
  - **Tiến độ D3 (2026-12-03): đã xây xong** (kế hoạch `docs/superpowers/plans/2026-12-02-d3-timeline-aspects.md`, 8 task). Nghiệm thu trên 4 nguồn thật (CPU): `docs/superpowers/bench/d3-results.md`. Đạt: chỉ khối bị đổi được encode lại (thẻ hook → khối đầu; một câu lời → đúng khối chứa câu, 14–38 % thời gian render lạnh), hoàn tác về trạng thái đã render 0 encode, xuất lại cùng tỉ lệ 1,6–3,4 s, 4 tỉ lệ QA ok, API nháp p95 5–9 ms, lớp phủ xem nhanh ≤ 4,3 ms/khung trên Chrome. **Không đạt:** lần chỉnh đầu tiên ngay sau job gốc encode lại toàn bộ khối (job gốc render một lượt, chưa nạp kho khối).

**D4. Âm thanh và nội dung.** Nhạc nền từ thư viện giấy phép rõ ràng (người dùng cấp thư mục) với ducking theo giọng; lồng tiếng AI qua TTS (nhà cung cấp cấu hình được: local hoặc API); dịch sub bằng LLM, sub nhiều ngôn ngữ; ghi chú "giọng AI" khi dùng TTS. Nghiệm thu: loudness trong ±1 LU quanh -14 LUFS sau khi trộn (loudnorm hai lượt; hiện QA chỉ cảnh báo khi lệch >2 LU); sub dịch đồng bộ thời gian.

**D5. Tìm nguồn.** Từ chủ đề (LLM mở rộng từ khoá) → tìm bằng yt-dlp/YouTube → lọc theo độ dài, chất lượng, có phụ đề → loại trùng → danh sách chờ duyệt; nhận playlist/kênh. Nghiệm thu: từ một chủ đề ra danh sách nguồn đã loại trùng và chấm điểm; người dùng duyệt trước khi dựng hàng loạt.

**D6. Đăng bài, lên lịch, thống kê** (theo yêu cầu người dùng: làm **chức năng ở mức cơ bản, chưa cần hoàn chỉnh**; không chặn các dự án khác). Hàng đợi đăng với bước duyệt bắt buộc; YouTube Shorts qua YouTube Data API; TikTok qua Content Posting API (cần ứng dụng được duyệt — nếu chưa có, phương án dự phòng là xuất gói sẵn sàng đăng: video + caption + hashtag + thời gian); lịch đăng; kéo số liệu xem/giữ chân về và gắn vào concept/nguồn để gợi ý lần sau. Nghiệm thu (mức cơ bản): có hàng đợi đăng + bước duyệt + lịch + gói xuất sẵn sàng đăng; bộ nối YouTube/TikTok viết theo giao diện chung và thử được khi người dùng cấp tài khoản; thống kê là phần mở rộng sau.

## 7. Chỉ số thành công

- Số đo gốc trước D1 ([baseline-2026-12-01.json](../bench/baseline-2026-12-01.json) và chạy kiểm `baseline-pre-d1`): `notcao` lạnh ~214 s / ấm ~58–75 s (`c7n_base`: 153 s, đỉnh VRAM 7858 MiB); `chorus` lạnh ~57 s / ấm ~39–41 s; 10 job `chorus` đồng thời `max_jobs=3` (có cache nguồn) mất **612,8 s**; panel Pillow tuần tự 8,08 s (sàn encode 3,15 s); mô hình (10 s audio): Demucs 1,46 s / 887 MB, Whisper medium 13,7 s / 1930 MB, CREPE full 1658 MB, CREPE tiny 230 MB.
- **Mốc so sánh bắt buộc:** kiến trúc hiện tại với `max_jobs=1` so với `max_jobs=3` (đã có sẵn trong cài đặt) — scheduler mới phải thắng mốc này, không chỉ thắng 'tuần tự'. Trong Đo nốt cao GPU chỉ bận ~10–20s trên 45–63s; LLM (8–18s, mạng) và CPU (mặt, panel, render) chiếm phần lớn, nên mục tiêu chính là chồng CPU/mạng/GPU, không phải 'GPU không rảnh'. Đã commit mốc `baseline-pre-d1` trước khi bắt đầu D1.
- Mục tiêu sau D1 và kết quả nghiệm thu thực tế ([d1-results.md](../bench/d1-results.md), giữ nguyên ngưỡng gốc):
  - Thông lượng 10 video `chorus` đồng thời ≥ 2× mốc `max_jobs=3` cũ: **ĐẠT** — `612,8 s` → `272,4 s` (`max_jobs=0`/auto=4, **2,25×**) và `246,7 s` (`max_jobs=3`, **2,48×**).
  - GPU không bị bỏ rảnh / không OOM khi bị tiến trình ngoài chiếm VRAM: **ĐẠT** — 4 job `notcao` đồng thời khi hog chiếm 6788 MiB chạy xong trong `248,3 s`, 0 OOM (tự rơi về CPU khi hết chờ VRAM).
  - Hai job cùng nguồn chỉ phân tích 1 lần: **ĐẠT** — single-flight gộp `audio_analysis` và `lyrics`.
  - Không OOM trong 50 job liên tiếp: **ĐẠT** — 50/50 job `single` hoàn tất trong `554,8 s`, 0 OOM, 0 rò lease/tiến trình/file tạm.
  - Chạy lại sau khi sửa chữ/hook với cache ≥ 5× nhanh hơn chạy lạnh: **KHÔNG ĐẠT ở ngưỡng tổng thời gian** — phần phân tích (`ingest`, `audio_analysis`, `shots_faces`, `lyrics`) đều `cached=true` và giảm **15,3×** (`36,87 s → 2,41 s`), nhưng tổng thời gian `chorus` chỉ giảm **1,69×** (`73,2 s → 43,3 s`; hoặc 4,95× so mốc `notcao` lạnh 214,3 s) do sàn encode lại `render` ffmpeg chiếm **38,2 s**. **Nguyên nhân & đề xuất:** khi sửa thẻ hook/chữ trên video 1080×1920, ffmpeg luôn phải encode lại toàn bộ độ dài clip (~30–40 s); không hạ ngưỡng tổng xuống, mà giải quyết ở D3 bằng xem trước proxy/overlay trên trình duyệt và chỉ re-encode đoạn đầu có thẻ hook (`concat -c copy` phần sau).
  - Huỷ (SIGTERM) & `SIGKILL` không để lại tiến trình mồ côi / file `.part` cụt / rò lease: **ĐẠT phần tiến trình & artifact** (0 tiến trình sót, 0 `.part`, artifact dở không commit); **lưu ý lease khi rảnh:** `Worker` hiện chưa tự gọi `reap()` định kỳ khi server rảnh nên lease chết sau SIGKILL chỉ được dọn khi có job/acquire tiếp theo hoặc gọi `reap()` (đưa vào final review).

## 8. Kiểm thử

- Đơn vị cho từng bước; test tương đương Rust ↔ Python; test lập lịch (giả lập tài nguyên, huỷ, thử lại); e2e với clip mẫu ngắn trong repo; benchmark có số liệu lưu lại để so sánh trước/sau; khung hình vàng (golden frame) cho đồ hoạ.

## 9. Rủi ro

- Bản quyền/Content ID với clip MV và nhạc nền → cảnh báo, chốt duyệt, chỉ dùng nhạc nền có giấy phép.
- API TikTok cần được duyệt, có thể chậm → có phương án xuất gói đăng thủ công.
- Tranh VRAM, giới hạn phiên NVENC → lập lịch theo ngân sách, kiểm tra thực tế.
- Chất lượng TTS tiếng Việt và nhận lời trên giọng hát còn hạn chế → nhà cung cấp cấu hình được, người dùng nghe duyệt.
- Chi phí API LLM/TTS khi chạy hàng loạt → ghi nhận chi phí, đặt hạn mức.

## 10. Quyết định của tôi (người dùng chưa chốt, có thể sửa)

- Thứ tự dự án 1→6 (người dùng được hỏi nhưng chỉ trả lời chọn cách A).
- SQLite + tiến trình worker thường trú thay vì Redis; SSE thay polling.
- Ngân sách VRAM mặc định 7GB; các ngưỡng 5%, 2×, thông lượng ≥2× ở trên.
- Bốn concept của D2, gồm "hợp âm" (người dùng chỉ nêu "phân tích hoà âm/hợp âm").
- Nhạc nền lấy từ thư mục người dùng cấp, không tự tải nhạc.
- Phạm vi kế hoạch: spec phủ D1–D6 nhưng **kế hoạch thực thi chỉ lập cho D1**; mỗi dự án sau có kế hoạch riêng khi tới lượt. Thứ tự cứng: D3 sau D2 (dùng chung cơ chế concept), D6 sau D5; D1 luôn trước.
- Truy cập server: **cần thêm kiểm tra** để giao diện/SSE/đăng bài luôn đòi mã truy cập khi bind ngoài localhost (hiện chỉ cảnh báo, và middleware chỉ chặn khi đã đặt mã). Token OAuth (D6) lưu riêng ở `data/secrets.json` quyền 600, không chung `settings.json`.
- VRAM và worker thường trú: bước đầu của D1 là **đo bộ nhớ từng mô hình**; worker chỉ giữ mô hình khi còn vừa ngân sách, job đang chờ luôn được ưu tiên hơn việc giữ mô hình nóng (đẩy ra theo LRU + hết thời gian rảnh).
- Vòng phản hồi thống kê: ở D6 chỉ **hiển thị gợi ý** (bảng + truy vấn); xếp hạng nguồn tự động là việc sau, khi đã có đủ dữ liệu.
- Nguồn nghiệm thu D2: dùng 6 video đã có trong `work/` cộng nguồn người dùng cấp; mỗi concept phải qua ít nhất 1 bài tiếng Việt có phụ đề và 1 bài không có.
- "Hợp âm" đặt **cuối D2** và xác nhận lại với người dùng trước khi làm (đây là suy đoán của mình).
- Chưa commit tài liệu này (repo chưa có commit nào, người dùng chưa yêu cầu).

## 10b. Kết quả audit (agent độc lập) và trạng thái xử lý trong D1

- **Tiền đề D1 [ĐÃ XỬ LÝ]:** đã đưa `torch==2.8.0`, `torchaudio==2.8.0`, `demucs==4.0.1`, `torchcrepe`, `nvidia-ml-py`, v.v. vào `[dependency-groups] gpu` với index `pytorch-cu128` trong `pyproject.toml`; bỏ trạng thái toàn cục `TIMER`/`ON_STAGE` và suy tiến độ từ số thứ tự tên bước, thay bằng `trace.py` (`Tracer`/`StageEvent`); commit mốc `baseline-pre-d1` và số đo `baseline-2026-12-01.json`.
- **Giới hạn luồng cho từng thư viện [ĐÃ XỬ LÝ]:** đã thêm `threads.py` (`apply_thread_caps`, `ffmpeg_global_args`, `input_thread_args`), đặt cap tại đầu vào CLI/runner và cho OpenCV, ctranslate2, ffmpeg (`-threads`), OMP/MKL/OPENBLAS.
- **NVENC [ĐÃ XỬ LÝ MỘT PHẦN]:** `has_encoder` có `@functools.cache` trong `media.py`; `sched.py` giới hạn `nvenc_sessions` (mặc định 3); `config.run_with_encoder_fallback` và `render.render` thống nhất dự phòng sang `libx264`. Giới hạn phiên NVENC cứng tối đa của driver vẫn chưa đo cô lập riêng (3 phiên chạy song song ổn định trong nghiệm thu).
- **Đo nốt cao không có `plan.json` [ĐỂ LẠI D3]:** dữ liệu panel vẫn nằm trong bộ nhớ/stage `panel`; thiết kế artifact cho chỉnh tay thuộc phạm vi D3.
- **Chính sách dọn dẹp & vân tay nguồn [ĐÃ XỬ LÝ]:** đã thêm `gc.py`, CLI `autoclip-vn gc [--apply] [--include-outputs] [--no-db]`, `migrate`, và cấu hình `retention_gb`/`retention_days`; `.store` định danh nguồn bằng `source_fingerprint` (kích thước + 3 khối 1 MiB đầu/giữa/cuối) trong `store.py` (còn `_ingest_file` giữ `sid` 8 MB đầu + size cho tương thích thư mục cũ).
- **Các mục "Chưa xác minh" trước D1 [ĐÃ ĐO]:** đã đo VRAM từng mô hình trên 10 s audio (`baseline-2026-12-01.json`) và toàn bài (`notcao`: đỉnh 6506 MiB trên D1 / 7858 MiB trên baseline), đo thông lượng 10 job song song (2,25×–2,48×), đo chế độ fallback CPU khi GPU bận (4 `notcao` trong 248,3 s, 0 OOM), và đo cổng Rust cho panel trên dữ liệu thật (`d1-rust-gate.md`: từ chối Rust, chọn multiprocess spawn 1,89×). Còn lại: giới hạn phiên NVENC tối đa của driver chưa ép đo riêng đến ngưỡng lỗi.

## 11. Còn mở, chỉ ảnh hưởng D6 (không chặn việc xây; hỏi khi người dùng muốn bật đăng thật)

- Đã có dự án Google Cloud với YouTube Data API được xác minh chưa? (App chưa xác minh bị ép đăng riêng tư và hạn mức thấp.)
- Đã có ứng dụng TikTok được duyệt chưa? Nếu chưa có gì, D6 chỉ nghiệm thu bằng gói xuất thủ công + lịch nhắc.
- Server có mở ra internet hay chỉ LAN/tunnel?

## 12. Để người xây quyết

Chọn thư viện cụ thể cho: nhận hợp âm, TTS tiếng Việt local, mô hình dịch; cấu trúc SSE/giao diện timeline (framework); cách đóng gói PyO3; định dạng bảng thống kê; chi tiết thuật toán lập lịch (ưu tiên, công bằng).
