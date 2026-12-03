# D3: kết quả nghiệm thu (trình chỉnh timeline và nhiều tỉ lệ)

Ngày đo: 2026-12-03, trên nhánh `d3-timeline`. Máy là WSL2 với 16 luồng logic (khoảng 8 nhân vật lý) và 23 GB RAM.
Bản đo là **CPU thuần**: venv không có torch, encode bằng x264 `veryfast`, tách giọng bằng HPSS, đo cao độ bằng
`librosa.pyin`, nhận lời bằng Whisper `medium` int8 chạy CPU.

Mọi số đo là render thật bằng ffmpeg. "Tức thì" chỉ áp dụng cho **lớp phủ xem nhanh trên proxy 360p trong trình
duyệt** (mục 7). Không có bản render thật nào dưới 3 s, trừ các bản không encode khối nào (chỉ ghép khối có sẵn và
chạy QA).

Cách chạy: `autoclip-vn bench d3 <nguồn> --kind chorus|single|notcao` (`bench.run_d3_bench`,
`bench.run_d3_notcao_bench`).
- DB, kho và đầu ra đều nằm trong một thư mục tạm.
- Nguồn được **đọc** từ `work/Youtube_*/source.mp4`.
- Mỗi bước chỉnh gửi **toàn bộ** tài liệu chỉnh sửa, giống cách Studio gửi bản nháp đi render.
- Số liệu thô nằm trong `d3-runs.json`; ảnh khung hình nằm trong `d3-frames/t8_*.jpg`.

Nguồn đo:

| Mã | Nguồn | Độ dài | Có phụ đề YouTube | Ghi chú |
|---|---|---|---|---|
| 9H | `Youtube_9HUGSN5oB5o` | 258 s, 1080p h264 | không | live, bố cục stack |
| 8Y | `Youtube_8YIujFa7ucI` | 340 s | có | concert, bố cục stack |
| AY | `Youtube_ayJY9ieBuEU` | 536 s, AV1, viền đen 1920×816 | có | MV, bố cục fill |
| NY | `Youtube_NYvJ3m0M9r8` | 246 s | có | chạy `chorus` và `single` |

Nạp bằng file cục bộ thì **không** đọc phụ đề json3 (giống D2), nên mọi nguồn đều nhận lời bằng Whisper. Kết quả:
- 9H: Whisper chỉ ra 2 câu.
- 8Y, AY, NY: 0 câu.

Với nguồn không có lời, bước "sửa một cue" được thay bằng **thêm** một câu vào giữa một khối ở giữa video (`cue_add`).
Riêng 8Y còn được đo thêm: thêm một câu, rồi sửa chữ của chính câu đó.

## 1. Chuỗi chỉnh `chorus`/`single`: thời gian thật và số khối encode

Cách đọc bảng:
- Ô ghi "giây · khối encode/tổng khối".
- "Lạnh 1 khối" là bước `10_render` của job gốc (render một lượt, không chia khối).
- Khối dài tối đa 10 s (`CHUNK_MAX_S=10`).

| Bước | 9H chorus | 8Y chorus | AY chorus | NY chorus | NY single |
|---|---|---|---|---|---|
| Job gốc, tổng (render lạnh 1 khối) | 123,5 s (53,4) | 109,3 s (73,9) | 40,7 s (20,0) | 67,6 s (47,0) | 29,5 s (17,3) |
| Sửa caption, lần chỉnh **đầu tiên** sau job | 64,2 · 6/6 | 72,2 · 6/6 | 25,5 · 6/6 | 56,0 · 7/7 | 24,2 · 6/6 |
| Sửa hashtag | 2,70 · 0/6 | 2,64 · 0/6 | 2,17 · 0/6 | 2,64 · 0/7 | 2,40 · 0/6 |
| Sửa thẻ hook | 8,67 · 1/6 [0] | 10,48 · 1/6 [0] | 4,74 · 1/6 [0] | 7,61 · 1/7 [0] | 4,67 · 1/6 [0] |
| Sửa 1 cue (hoặc thêm 1 cue) | 12,39 · 1/6 [3]=[3] | 11,12 / sửa chữ 10,70 · 1/6 [3]=[3] | 6,20 · 1/6 [3]=[3] | 9,44 · 1/7 [3]=[3] | 6,49 · 1/6 [3]=[3] |
| Cue so với render lạnh 1 khối | **23 %** | **14–15 %** | **31 %** | **20 %** | **38 %** |
| Kéo `end` đoạn 2 lùi 2 s | 35,89 · 3/6 | 35,90 · 3/6 | 19,28 · 3/6 | 31,24 · 3/7 | (1 đoạn) |
| Thêm đoạn mới 8 s | 16,47 · 1/7 | 14,83 · 1/7 | 8,96 · 1/7 ¹ | 14,19 · 1/8 | 9,79 · 1/7 |
| Hoàn tác 1 / 2 / 3 | 2,66 / 7,49 / 2,97 · 0 | 2,83 / 6,86 / 2,66 · 0 | 2,33 / 8,85 / 2,65 · 0 | 2,42 / 6,98 / 2,43 · 0 | 2,57 / 2,55 / 2,55 · 0 |
| Làm lại | 2,77 · 0 | 2,35 · 0 | 2,55 · 0 | 2,43 · 0 | 2,49 · 0 |
| Render lại sau `gc` | 2,80 · 0 | 2,36 · 0 | 2,82 · 0 | 2,45 · 0 | 2,48 · 0 |

[i] là chỉ số khối thực sự encode. Dấu "=" nghĩa là trùng với khối chứa cue (tính từ `plan_chunks`). Lần hoàn tác
thứ 2 chậm hơn (7–9 s) dù không encode khối nào. Ở bước đó cửa sổ đoạn 2 đổi lại nên phải dựng lại plan (cắt
cảnh/mặt qua Store, đều trúng cache) và dựng lại âm thanh.

¹ QA của trạng thái này **không ok** ("Có 1 đoạn đen", 53,2–53,8 s). Đoạn mới do bench tự chọn ở 415,9–423,9 s của
MV AY và rơi đúng vào một cảnh chuyển đen. Đây là QA bắt đúng lỗi nội dung, không phải lỗi render. Hoàn tác về
trạng thái trước thì QA ok.

## 2. Xuất 4 tỉ lệ (lạnh rồi ấm) và proxy

| Tỉ lệ | 9H lạnh / ấm | 8Y | AY | NY chorus | NY single | QA, kích thước, LUFS |
|---|---|---|---|---|---|---|
| 9:16 (`video.mp4`) | xem bảng trên | | | | | ok cả 5 · 1080×1920 · −13,5…−14,0 (single −12,8) |
| 4:5 | 45,3 / 2,12 | 42,6 / 2,00 | 20,1 / 1,99 | 38,0 / 1,78 | 18,9 / 1,99 | ok · 1080×1350 · cùng LUFS |
| 1:1 | 16,0 / 2,07 | 16,7 / 1,81 | 17,9 / 1,61 | 15,4 / 1,75 | 15,8 / 1,79 | ok · 1080×1080 |
| 16:9 | 23,3 / 3,40 | 23,6 / 2,26 | 23,8 / 2,15 | 21,3 / 2,47 | 21,2 / 2,55 | ok · 1920×1080 |

- Bản xuất lạnh luôn encode lại mọi khối, vì mỗi tỉ lệ có khung, chữ và crop riêng. 4:5 lạnh chậm gấp 2–3 lần 1:1
  khi nguồn dùng bố cục stack (9H, 8Y, NY), do nền mờ `boxblur` ở nửa dưới. Với bố cục fill (AY), 4:5 chỉ mất 20 s.
- Bản xuất ấm cùng tỉ lệ (không đổi gì) chỉ ghép khối và chạy QA: 1,6–3,4 s.
- Sau một lần render lại, các bản xuất cũ bị xoá (đúng thiết kế). Xuất lại 3 tỉ lệ cho dự án 9H khi khối đã có: 7,3 s
  qua CLI `export`.
- Proxy 360p/15 fps của cả nguồn: 9H 13,2 s/22,9 MB; 8Y 16,0 s/31,0 MB; AY (AV1, 536 s) 25,9 s/29,4 MB; NY
  11,8 s/22,6 MB. Gọi lần hai trúng cache (0,0 s).
- Phát proxy qua API: `GET .../proxy.mp4` với `Range: bytes=0-1023` trả 206 (1024 byte), `bytes=-4096` trả 206. Trình
  duyệt thật (headless chromium) phát và tua được proxy trong trình chỉnh.

## 3. Đo nốt cao (`notcao`)

| | 9H (G#4) | AY (D5, viền đen) |
|---|---|---|
| Job gốc | lần đầu: `11_render` 22,4 s; `9_llm` 116,5 s (gồm tải và chạy Whisper `medium` lần đầu); chạy lại 18,1 s | 58,4 s (`11_render` 16,1 s) |
| `notcao_edit.json` sau job | có | có |
| Đổi hook | 14,18 s · **panel dùng cache** | 17,18 s · **panel dùng cache** |
| Đổi một nốt (+1 bán cung) | 17,71 s · vẽ lại panel 3,6 s | 22,35 s · vẽ lại panel 4,3 s |
| Dời cửa sổ −4 s | 23,36 s · vẽ lại panel 8,9 s | 29,21 s · vẽ lại panel 11,3 s; cảnh báo "Bỏ 2 nốt nằm ngoài cửa sổ", "Phần cửa sổ mới mở thêm chưa có nốt/lời" |
| Xuất 4:5 + 1:1 + 16:9 | 39,8 s | 50,6 s |
| QA 4 tỉ lệ | ok · đúng kích thước · −13,7 LUFS | ok · −14,0 LUFS |

Notcao chưa có cache khối, nên mỗi lần dựng lại vẫn encode cả video 32 s (khoảng 13–16 s). Khi chỉ đổi hook, phần
tiết kiệm được là bước vẽ panel.

## 4. API nháp, lớp phủ xem nhanh, tài nguyên

- **API nháp** (FastAPI TestClient, SQLite WAL, 100 snapshot, `PUT draft` rồi 99 lần `undo`, mỗi nguồn một lần):
  - p95 push: 5,6–7,9 ms.
  - p95 undo: 5,2–8,7 ms.
  - `undo` với rev cũ trả 409.
- **Lớp phủ xem nhanh**:
  - Node (`test_preview_update_budget`, 8 đoạn, 500 cue): pass, dưới 16 ms.
  - Chrome thật (headless chromium 360p proxy, server cổng 8799, dữ liệu tạm), vòng 600 lần đổi thời điểm cộng ép
    bố cục: p95 0,3–0,6 ms, tối đa 4,3 ms.
  - Khi phát thật 4 s: `drawPreview` p95 0,2–0,5 ms, tối đa 1,9 ms, khung rAF p95 16,7–16,8 ms (60 Hz).
  - Đo đủ 4 tỉ lệ cho cả dự án chorus và Notcao. Console không có lỗi.
- **Tài nguyên**:
  - RSS lớn nhất của tiến trình bench là 2,4–4,3 GB (Whisper medium); tiến trình con là 4,7 GB. Không có OOM.
  - Sau mỗi chuỗi: không còn `ffmpeg` nào chạy; không còn `.part`, `.gfx-*`, `.nc-*` hay `*.concat.*` trong đầu ra
    và kho.

### Đĩa và `gc`

Kho khối `vchunk` của mỗi nguồn sau cả chuỗi chỉnh (9:16) và 3 tỉ lệ:

| Nguồn | Kho khối | Số khối | Proxy | Tiếng |
|---|---|---|---|---|
| 9H | 130 MB | 30 | 23 MB | 3,5 MB |
| 8Y | 146 MB | 31 | 31 MB | 3,6 MB |
| AY | 73 MB | 30 | 30 MB | 3,6 MB |
| NY (chorus + single) | 230 MB | 61 | 23 MB | 6,2 MB |

- Mỗi lần chỉnh làm kho tăng theo số khối encode lại:
  - sửa hook: +2–4 MB;
  - kéo điểm ra: +9–15 MB;
  - mỗi tỉ lệ xuất lạnh: +6 khối.
- Hoàn tác và làm lại không tăng gì.
- Chạy `gc` ngay sau chuỗi chỉnh, với ngân sách 1 MB: **0 mục** bị chọn. Mọi thứ vừa dùng trong 30 phút đều được
  giữ. Sau đó render lại trạng thái hiện tại: 0 khối encode, QA ok.
- Giả lập `gc` 2 giờ sau, ngân sách bằng nửa kho: chọn 31–89 mục theo LRU. Mục bị chọn gồm khối cũ, cửa sổ cắt
  cảnh/lời cũ và index.
  - Khối của plan hiện tại được chạm cuối nên bị dọn sau cùng, nhưng **không có cơ chế giữ riêng** khối "đang
    dùng".
  - Nếu bị dọn, lần render sau chỉ encode lại khối đó; video đã xuất không bị ảnh hưởng.
- Nên đặt `retention_gb`, hoặc chạy `autoclip-vn gc --max-gb N --apply`, sau các phiên chỉnh dài.

## 5. Mắt kiểm khung hình (`d3-frames/t8_*.jpg`)

Mỗi ảnh ghép 4 thời điểm của một tỉ lệ:
- chorus: 2 s (thẻ hook), khoảng 10 s, khoảng 27 s (có lời) và khoảng 40 s;
- Notcao: 3 s (hook), 15 s, nốt đỉnh, 30 s.

- **9:16**:
  - Không có chữ tràn khung.
  - Tiêu đề chỉ hiện sau khi thẻ hook tắt (ASS đặt tiêu đề bắt đầu tại `hook.end`), nên **không** có cảnh tiêu đề
    nằm khuất sau thẻ.
  - Hook dài 4 dòng (fallback LLM) vẫn nằm gọn trong thẻ.
  - Khung kênh không đè nội dung chính.
  - Ở AY (fill, cận mặt) tiêu đề cố định ở khoảng 66 % chiều cao, rơi vào vùng cằm và tay của nhân vật trong cảnh
    cận.
- **4:5**:
  - Thẻ hook và tiêu đề không chồng nhau, chữ không tràn.
  - Với stack, vùng video ngắn hơn và phần nền mờ lớn.
  - Ở cảnh cận của AY, tiêu đề đè phần dưới mặt, giống 9:16.
- **1:1**:
  - Thẻ hook nằm giữa phía trên khung fill và **che mặt người** trong 5,5 s đầu (9H: mặt ca sĩ; 8Y: mặt vũ công
    bên trái).
  - Tiêu đề nằm giữa khung, đè lên thân người.
  - Chữ không tràn khung. Đây là nhược điểm bố cục, không phải lỗi tràn chữ.
- **16:9**:
  - Tiêu đề ở góc dưới trái, lời ở giữa dưới. Lề dưới của lời khoảng 65 px trên 1080 px, không sát mép.
  - Thẻ hook ở trên trái không che mặt (9H).
  - Nguồn có viền đen (AY) được crop theo `content_box` nên không còn dải đen.
- **Notcao 4 tỉ lệ**:
  - Panel được co đều. Ở 1:1 và 16:9 panel có lề hai bên hoặc nằm nửa phải.
  - Hook nằm trên video. Ở 9:16 và 1:1 hook đi ngang qua đầu người trong cảnh mở.
  - Sau khi dời cửa sổ, 2 nốt bị bỏ (đúng cảnh báo), nên các ô THẤP NHẤT/CAO NHẤT/GIỮ LÂU NHẤT hiện "–" tới gần nốt
    đỉnh. Cuối video, "thấp nhất" và "cao nhất" cùng là D5. Hạn chế này đã biết từ T6: nới cửa sổ không tự suy ra
    nốt mới.
  - Đường cao độ trên bản CPU (HPSS + pyin) thưa, chỉ ra từng chấm.

## 6. Ngưỡng nghiệm thu

| # | Ngưỡng | Kết quả |
|---|---|---|
| 1 | Sửa caption/hashtag: 0 khối encode, ≤ 5 s | **KHÔNG ĐẠT ở lần chỉnh đầu tiên sau job gốc**: 6–7/7 khối, 24–72 s. Job gốc render một lượt (`render.render`) nên kho chưa có khối nào. Từ lần chỉnh thứ hai trở đi thì **ĐẠT**: 0 khối, 2,2–2,7 s ở cả 5 lần chạy |
| 2 | Sửa 1 cue ≤ 40 % render lạnh 1 khối **và** chỉ khối chứa cue | **ĐẠT**: 14–38 %; khối encode luôn bằng đúng khối chứa cue. NY single 38 % là sát ngưỡng |
| 3 | Sửa thẻ hook chỉ encode khối đầu | **ĐẠT** (khối [0], 5/5 lần chạy) |
| 4 | Hoàn tác về trạng thái đã render: 0 encode | **ĐẠT** (15/15 lần hoàn tác và 5/5 lần làm lại, 2,3–8,9 s) |
| 5 | Xuất lại cùng tỉ lệ khi ấm ≤ 5 s | **ĐẠT** (1,6–3,4 s) |
| 6 | 4 tỉ lệ QA ok, đúng kích thước, LUFS −14 ± 2, mắt kiểm | **ĐẠT** về QA, kích thước và LUFS (−12,8…−14,0). Nhận xét bố cục ở mục 5: 1:1 che mặt khi hiện thẻ hook; tiêu đề cố định đè cằm trong cảnh cận |
| 7 | Lớp phủ ≤ 16 ms/khung (node + Chrome thật) | **ĐẠT** (node pass; Chrome p95 ≤ 0,6 ms, tối đa 4,3 ms) |
| 8 | API push/undo p95 ≤ 50 ms với 100 snapshot | **ĐẠT** (5–9 ms) |
| 9 | Notcao: đổi hook không vẽ lại panel; so với job gốc | **ĐẠT**: panel dùng cache ở cả 2 nguồn. Dựng lại 14–17 s, so với `11_render` 16–22 s của job gốc (job gốc tổng 58 s / 200 s lạnh) |
| 10 | Không OOM, không tiến trình hoặc `.part` mồ côi, `gc` không xoá nhầm khối còn dùng | **ĐẠT** khi chạy ngay sau chuỗi chỉnh (0 mục bị chọn, render lại 0 encode). Lưu ý: khi quá 30 phút và vượt ngân sách, LRU có thể dọn cả khối của plan hiện tại; hậu quả chỉ là encode lại |

Thời gian render thật đo được: job gốc render 17–74 s; lần chỉnh đầu 24–72 s; các lần chỉnh sau 2–36 s.

## 7. Lỗi thật tìm thấy khi nghiệm thu (đã sửa, có test)

1. **Xem nhanh hiện tiêu đề và lời dưới thẻ hook**, trong khi bản render (`subtitles.build_ass`) chỉ cho chúng hiện
   từ `hook.end`. Ở 9:16 và 4:5, tiêu đề trong xem nhanh nằm khuất sau thẻ. Cue vắt qua cuối thẻ nhưng chỉ còn
   dưới 0,3 s thì render bỏ, còn xem nhanh vẫn hiện.
   - Sửa: `previewAt` dùng đúng luật của `build_ass` (tiêu đề cần ≥ 0,5 s, cue cần ≥ 0,3 s sau thẻ).
   - Test: `test_previewat_hides_title_and_cue_under_hook_like_render` (khẳng định cũ "cue hiện dưới thẻ" đã được sửa
     cho đúng bản render). Đã kiểm lại trên Chrome.
2. **Nút tỉ lệ trong trình chỉnh không đổi màu khi bấm**: chỉ `drawStatus` cập nhật lớp `on`.
   - Sửa: bấm nút thì gọi `drawStatus()`.
   - Kiểm trên Chrome (`t8_editor_preview_16x9.jpg`). Không có test node vì đây là mã DOM.
3. **Log job Notcao có traceback `SystemExit: 143`**: lỗi có từ D1. Khi `pitch_panel._render_parallel` xong, `Pool`
   gọi `terminate` lên worker đang rảnh, và handler SIGTERM in traceback vào stderr của job.
   - Sửa: gọi `close()` và `join()` sau khi `map` thành công.
   - Test: `test_parallel_success_exits_workers_quietly`. Trước khi sửa, test fail 2/3 lần; sau khi sửa pass 3/3.
4. Nhỏ, trong bench: kết quả concept `notcao` không có khoá `out_dir`. Bench lấy thư mục từ `video`.

Thêm cho nghiệm thu: `rerender` trả thêm `chunks.encoded_idx` (chỉ số khối đã encode), để bench kiểm "chỉ khối
chứa cue".

## 8. Hạn chế còn lại và mục không đạt (chưa sửa, lớn hơn phạm vi sửa nhỏ)

- **Lần chỉnh đầu tiên sau job gốc encode lại toàn bộ** (ngưỡng 1). Cách sửa: cho `render_stage` của
  chorus/single render qua `render_chunks.render_incremental`, hoặc nạp sẵn khối khi job xong. Việc này đổi đường
  render của job gốc và các test engine, nên cần một task riêng.
- **Kéo điểm ra của một đoạn encode lại mọi khối của đoạn đó** (3/6). Nguyên nhân là `plan_chunks` chia đều mỗi đoạn,
  nên đổi độ dài đoạn làm dời mọi ranh giới khối. Cửa sổ đổi cũng có thể làm crop đổi. Chia khối neo ở đầu đoạn
  (10 s, 10 s, phần dư) sẽ giữ được các khối đầu.
- Độ lệch A/V ≤ 1 khung mỗi khối: theo cổng đo T3, chênh độ dài hình/tiếng là 0,000 s và mối nối khớp từng khung. Lần
  nghiệm thu này chỉ kiểm QA, không đo lại PSNR mối nối.
- Notcao: panel co đều ở tỉ lệ khác 9:16; chưa có cache khối; nới cửa sổ không tự suy ra nốt/lời mới.
- Xem nhanh dùng font hệ thống và vị trí gần đúng: bỏ qua `content_box`, nền mờ stack chỉ là gradient.
- Nếu đặt `CHUNK_MAX_S=0`: một khối duy nhất, không có mối nối, nhưng sửa cue/hook sẽ encode lại cả video. Không cần
  dùng đường lùi này, vì thiết kế khối đã qua cổng đo T3 và lần nghiệm thu này.
- Bố cục 1:1 đặt thẻ hook giữa khung nên che mặt người. Tiêu đề ở vị trí cố định có thể đè mặt trong cảnh cận (9:16,
  4:5).
- Lời từ Whisper trên CPU, nạp bằng file cục bộ, rất thưa (0–2 câu). Nạp file cục bộ không dùng phụ đề YouTube nên
  chưa nghiệm thu được nguồn "có phụ đề" theo đúng nghĩa (giống D2).
