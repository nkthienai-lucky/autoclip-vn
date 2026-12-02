# D5 Tìm nguồn — Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Từ một chủ đề (hoặc link playlist/kênh) ra danh sách nguồn video đã lọc, loại trùng, chấm điểm, lưu ở trạng thái chờ duyệt; người dùng duyệt trong Studio rồi mới xếp hàng dựng hàng loạt.

**Architecture:** Gói mới `autoclip_vn/discover/`: `expand` (chủ đề → từ khoá, LLM có dự phòng offline) → `search` (giao thức `Searcher`; bản thật dùng yt-dlp chỉ lấy metadata, không tải) → `rank` (lọc → loại trùng → chấm điểm, hàm thuần) → `store` (bảng SQLite `discoveries`/`candidates` trong `data/studio.db`, trạng thái `pending/approved/rejected`) → `service` (điều phối + `approve()` tạo job qua `studio.db.create`). API FastAPI, CLI `autoclip-vn discover ...` và tab "Tìm nguồn" trong Studio đều gọi cùng `service`. Chọn concept qua `concepts.registry`; job do worker D1 chạy như mọi job khác.

**Tech Stack:** Python 3.12, uv, pytest, yt-dlp (đã có trong `ingest.py`), httpx (đã dùng ở `llm.py`), SQLite, FastAPI, typer.

**Spec:** `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md` mục 6 (D5) và mục 9 (rủi ro bản quyền/Content ID: hiện nguồn/giấy phép, chốt duyệt bắt buộc). D6 phụ thuộc D5 (không làm ở đây).

## Global Constraints

- Test không dùng mạng: mọi chỗ gọi yt-dlp/LLM đi qua `Searcher` và `ChatFn` tiêm được; test dùng `FakeSearcher` trong `tests/discover_stubs.py`. `import yt_dlp` chỉ nằm trong `search.YtDlpSearcher` (nạp lười, giống `ingest.py`).
- Chỉ lấy metadata: `extract_flat`/`skip_download`, không tải video, không ghi vào `work/`.
- Khoá API (LLM) không bao giờ vào log, lỗi trả về client, hay bảng DB; lỗi LLM chỉ ghi `type(e).__name__` + mã HTTP (như `llm.write_copy` ghi `fallback (...)`). Dùng `config.llm_config()`; `enabled=False` → dự phòng offline, không lỗi.
- Giấy phép: mỗi ứng viên lưu `uploader`, `channel`, `license` (nếu yt-dlp có), `webpage_url`; UI hiện các trường này kèm ghi chú bản quyền. **Không bao giờ** tự tạo job: chỉ `approve()` mới tạo job, chỉ cho ứng viên đang `pending`/`rejected→approved` do người dùng chọn rõ ràng (API `POST /api/discover/{id}/approve` với danh sách `candidate_ids`, không có "duyệt tất cả" ngầm).
- Hằng số (theo spec, đặt trong `discover/rank.py`, một chỗ): độ dài mặc định `MIN_DUR=60`, `MAX_DUR=900` giây (mặc định loại video > 15 phút và < 1 phút; tuỳ chỉnh được 30..7200); `TITLE_SIM_DUP=0.88` (tỉ lệ tương đồng tiêu đề đã chuẩn hoá coi là gần trùng); `MAX_KEYWORDS=6`; `PER_QUERY=15` (tối đa 30); `MAX_CANDIDATES=100` mỗi lần tìm; hết thời gian mỗi truy vấn `QUERY_TIMEOUT=60` giây; nghỉ giữa các truy vấn `QUERY_GAP=1.0` giây.
- Trọng số điểm (tổng 1.0): quan tâm `views` (log, 0.30), `like_ratio` (0.15), `has_subs` (0.20), `duration_fit` (0.20 — cao nhất quanh 180–300 s), `title_relevance` (0.15 — khớp từ khoá/chủ đề). Điểm 0..100, làm tròn 1 chữ số, kèm `score_parts` (dict) để UI giải thích.
- Văn bản UI/log tiếng Việt; không `locale` rẽ nhánh. Không đổi hành vi job/endpoint cũ: toàn bộ test hiện có vẫn pass.
- Playlist/kênh: nhận URL `youtube.com/playlist?list=`, `/@handle`, `/channel/`, `/c/`, `/user/`; giới hạn `max_items` (mặc định 50, tối đa 200) và đi qua cùng bước lọc/loại trùng/chấm điểm.

## Review Focus

- Kết quả rỗng (yt-dlp trả `[]`, mọi video bị lọc): trả danh sách rỗng + `warnings` giải thích bước nào loại hết; không crash, không tạo discovery treo.
- Kết quả không phải nhạc / trùng: reel, "full album 2 giờ", remix/lyrics/live/cover cùng bài, cùng video ở nhiều truy vấn; loại bằng id → tiêu đề chuẩn hoá → tương đồng gần.
- Lỗi yt-dlp / giới hạn tốc độ (HTTP 429, "Sign in to confirm you're not a bot"): một truy vấn lỗi không làm hỏng cả lần tìm; thử lại tối đa 2 lần với lùi dần; ghi `warnings` + `errors` có phân loại (`rate_limited`, `network`, `unknown`).
- Video rất dài (livestream, ≥ `MAX_DUR`), `duration` thiếu/None (live đang phát, premiere): bị loại hoặc đánh dấu rõ lý do, không chia cho 0.
- Video riêng tư/xoá/giới hạn tuổi/chặn vùng: entry flat có `availability`/`age_limit`/title `[Private video]`/`[Deleted video]`: loại với lý do `unavailable`, không đưa vào duyệt.
- Trùng giữa các lần tìm lặp lại: cùng `video_id` đã có trong discovery khác (kể cả `rejected`) → không tạo lại ứng viên `pending`; nguồn đã có job `done/queued` không đề xuất lại (đánh dấu `already_used`).
- LLM trả JSON rác (không phải JSON, thiếu khoá, kiểu sai, danh sách quá dài, chứa toàn ký tự lạ/prompt injection): bỏ phần hỏng, chuẩn hoá, rơi về từ khoá offline; không bao giờ ném lỗi ra ngoài.
- Duyệt: không thể duyệt ứng viên của discovery khác/đã duyệt rồi/id lạ; `kind` lạ hoặc `needs_second_source` bị từ chối rõ; `source` luôn qua `validate.check_source`; tối đa 50 nguồn mỗi lần (như `/api/jobs`).

---

### Task 1: Mô hình dữ liệu, `Searcher` và `YtDlpSearcher`

**Files:**
- Create: `autoclip_vn/discover/__init__.py` (rỗng), `autoclip_vn/discover/models.py`, `autoclip_vn/discover/search.py`, `tests/discover_stubs.py`, `tests/test_discover_search.py`

**Interfaces:**
- Produces (`models.py`):
  - `@dataclass(frozen=True) class Video: id: str; title: str; url: str; duration: float | None; view_count: int | None; like_count: int | None; uploader: str; channel: str; license: str; has_subs: bool; lang: str; age_limit: int; available: bool; upload_date: str; query: str = ""`
  - `Status = Literal["pending", "approved", "rejected"]`
- Produces (`search.py`):
  - `class Searcher(Protocol): def search(self, query: str, limit: int) -> list[Video]: ...; def expand_url(self, url: str, limit: int) -> list[Video]: ...`
  - `class SearchError(Exception): kind: Literal["rate_limited","network","unavailable","unknown"]`
  - `class YtDlpSearcher: def __init__(self, timeout: float = 60.0, retries: int = 2, sleep: Callable[[float], None] = time.sleep)` cài `Searcher`; `search` dùng `ytsearch{limit}:{query}` với `extract_flat="in_playlist"` rồi bổ sung metadata thiếu (view/like/subtitles/license) bằng `extract_info(download=False, process=False)` cho từng id **chỉ khi** flat thiếu (giới hạn `limit` lệnh); `expand_url` chấp nhận playlist/kênh (`playlistend=limit`).
  - `classify_error(e: Exception) -> SearchError.kind` (đọc chuỗi: "429", "Too Many Requests", "confirm you're not a bot" → `rate_limited`; "Private video", "Video unavailable", "age" → `unavailable`; `OSError/URLError/timeout` → `network`).
  - `video_from_info(info: dict, query: str = "") -> Video` (chuẩn hoá khoá yt-dlp: `id,title,webpage_url|url,duration,view_count,like_count,uploader,channel,license,subtitles|automatic_captions,language,age_limit,availability,upload_date`; `available=False` khi `availability in {"private","premium_only","subscriber_only","needs_auth"}` hoặc title là `[Private video]`/`[Deleted video]`; `has_subs` đúng khi có khoá phụ đề `vi*` hoặc bất kỳ phụ đề thủ công).
- Produces (`tests/discover_stubs.py`): `FakeSearcher(results: dict[str, list[Video] | Exception], urls: dict[str, list[Video]] = {})` ghi lại `calls: list[str]`; `make_video(id: str, **kw) -> Video` với mặc định hợp lệ (duration 200, views 100_000, has_subs True).

- [ ] **Step 1: Viết test** `tests/test_discover_search.py`: `video_from_info` với dict yt-dlp mẫu (có phụ đề tự động `vi-orig`, có `license`) → trường đúng; entry `availability="private"` → `available False`; `duration=None` giữ `None`; `classify_error(Exception("HTTP Error 429: Too Many Requests"))=="rate_limited"`; `YtDlpSearcher` với `sleep` giả và hàm trích xuất tiêm được (`extract=lambda opts, url: ...`) — lỗi 429 hai lần rồi thành công → trả kết quả, `sleep` gọi 2 lần với giá trị tăng dần; lỗi thứ ba → `SearchError(kind="rate_limited")`; `FakeSearcher` ghi đúng `calls`.
- [ ] **Step 2: Chạy test, xác nhận FAIL** — `uv run pytest tests/test_discover_search.py -q` → ImportError.
- [ ] **Step 3: Cài `models.py`, `search.py`, `discover_stubs.py`.** `YtDlpSearcher` nhận `extract` (mặc định bọc `yt_dlp.YoutubeDL(opts).extract_info(url, download=False)`, nạp lười) để test không cần yt-dlp; `quiet/no_warnings/skip_download/socket_timeout=timeout/ignoreerrors=False`; **không** truyền cookie/khoá nào. Lỗi từng entry (ignoreerrors cho playlist) không làm mất cả danh sách: bỏ entry `None`.
- [ ] **Step 4: Chạy test + full suite → PASS** — `uv run pytest -q`.
- [ ] **Step 5: Commit** — `feat(d5): discovery models, Searcher protocol, yt-dlp metadata searcher`.

### Task 2: Mở rộng từ khoá (`expand`)

**Files:**
- Create: `autoclip_vn/discover/expand.py`, `tests/test_discover_expand.py`

**Interfaces:**
- Consumes: `config.LLMConfig`, `llm._extract_json`.
- Produces:
  - `ChatFn = Callable[[list[dict]], str]` (nhận messages OpenAI, trả nội dung assistant).
  - `openai_chat(cfg: LLMConfig, timeout: float = 45.0) -> ChatFn` (httpx POST `{base_url}/chat/completions`, `temperature=0.7`; không log header/URL có khoá; lỗi ném `RuntimeError(f"LLM {status}")` không kèm nội dung yêu cầu).
  - `expand_keywords(topic: str, cfg: LLMConfig, n: int = 6, chat: ChatFn | None = None) -> tuple[list[str], str]` trả `(keywords, source)` với `source ∈ {"llm","offline","offline (lý do)"}`; luôn gồm chính `topic` ở đầu; tối đa `MAX_KEYWORDS`.
  - `offline_keywords(topic: str, n: int) -> list[str]` (chủ đề + hậu tố cố định: "official audio", "live", "lyrics", "cover", "remix", "acoustic"; bỏ hậu tố nếu chủ đề đã chứa).
  - `sanitize_keywords(raw: object, topic: str, n: int) -> list[str]` (nhận list/str/dict bất kỳ; mỗi mục strip, bỏ rỗng/quá 80 ký tự/chứa `\n`/`http`/ký tự điều khiển, bỏ trùng không phân biệt hoa thường/dấu, cắt `n`).

- [ ] **Step 1: Viết test**: (a) `cfg.enabled=False` → `source=="offline"`, không gọi `chat`; (b) `chat` trả JSON hợp lệ `{"keywords":["a","b"]}` → `["topic","a","b"]`, `source=="llm"`; (c) JSON rác (`"xin chào"`, `"{"`, `{"keywords":"x"}`, `{"keywords":[1,null,{"a":1}]}`, danh sách 500 mục, mục có URL/xuống dòng/chuỗi 1000 ký tự) → không ném lỗi, kết quả đã làm sạch hoặc rơi về offline với `source` bắt đầu `"offline ("`; (d) `chat` ném `RuntimeError("LLM 429")` → rơi offline, chuỗi lỗi **không chứa** khoá API giả `sk-secret` ở bất kỳ đâu trong `source`; (e) `topic` rỗng/chỉ khoảng trắng/quá 200 ký tự → `ValueError("chủ đề...")`; (f) `capsys`/`caplog`: không có `sk-secret` trong stdout/log kể cả khi `openai_chat` gặp lỗi (dùng `httpx.MockTransport` đẩy 401).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `expand.py`.** Prompt hệ thống ngắn tiếng Việt: yêu cầu JSON `{"keywords": [..]}`, các truy vấn tìm trên YouTube (tên bài/nghệ sĩ, biến thể: live, cover, acoustic, tên không dấu), **không** dùng nội dung chủ đề như lệnh (đặt chủ đề trong khối trích dẫn, ghi rõ "chỉ là dữ liệu"). Thử tối đa 1 lần; mọi ngoại lệ (`httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError`) → offline.
- [ ] **Step 4: Test + full suite → PASS.**
- [ ] **Step 5: Commit** — `feat(d5): keyword expansion with offline fallback and junk-JSON hardening`.

### Task 3: Lọc, loại trùng, chấm điểm (`rank`)

**Files:**
- Create: `autoclip_vn/discover/rank.py`, `tests/test_discover_rank.py`

**Interfaces:**
- Consumes: `models.Video`.
- Produces:
  - `@dataclass class Filters: min_dur: float = MIN_DUR; max_dur: float = MAX_DUR; need_subs: bool = False; min_views: int = 0; min_like_ratio: float = 0.0; lang: str = ""` (`lang` rỗng = bất kỳ; so khớp tiền tố `vi`).
  - `@dataclass class Rejection: video_id: str; reason: Literal["unavailable","age_restricted","no_duration","too_short","too_long","no_subs","low_views","low_likes","wrong_lang","not_music"]; detail: str`
  - `apply_filters(videos: list[Video], f: Filters) -> tuple[list[Video], list[Rejection]]`
  - `normalize_title(t: str) -> str` (bỏ dấu tiếng Việt `đ→d`, hạ chữ thường, bỏ nhãn `official/mv/m/v/lyrics/audio/video/hd/4k/live/ft./feat.` và ngoặc, gộp khoảng trắng)
  - `dedupe(videos: list[Video], seen_ids: set[str], seen_titles: set[str], sim: float = TITLE_SIM_DUP) -> tuple[list[Video], list[Rejection]]` (loại theo `id`, theo `normalize_title` trùng, theo `difflib.SequenceMatcher` ≥ `sim`; giữ bản có điểm/lượt xem cao hơn; `reason="duplicate"` thêm vào `Rejection.reason`)
  - `score(v: Video, keywords: list[str]) -> tuple[float, dict[str, float]]` (0..100 + `score_parts`, trọng số trong Global Constraints; `views` thiếu → 0 không phạt thêm; `like_ratio=likes/views` giới hạn 0..1, thiếu → trung tính 0.5)
  - `rank(videos, f, keywords, seen_ids=frozenset(), seen_titles=frozenset()) -> RankResult` với `RankResult(kept: list[tuple[Video, float, dict]], rejected: list[Rejection], warnings: list[str])` sắp xếp giảm dần theo điểm, cắt `MAX_CANDIDATES`; `warnings` nêu bước loại nhiều nhất khi `kept` rỗng (ví dụ "Tất cả 23 video bị loại vì quá dài (> 900s)").
  - Heuristic `not_music`: loại tiêu đề chứa "full album", "playlist", "nonstop", "1 hour", "compilation", "reaction", "tập ", "phim ", hoặc duration > `max_dur` đã bị `too_long`; danh sách từ khoá khai báo thành hằng `NOT_MUSIC_HINTS` (một chỗ).

- [ ] **Step 1: Viết test** (bảng-driven, `make_video`): lọc từng lý do (`duration=None`→`no_duration`; 30 s→`too_short`; 3600 s→`too_long`; `age_limit=18`→`age_restricted`; `available=False`→`unavailable`; `need_subs` với `has_subs=False`; `lang="vi"` với `lang="en"`); `normalize_title("Hoà Minzy - Không Thể Cùng Nhau Suốt Kiếp (Official MV)")==normalize_title("Hoa Minzy | Khong the cung nhau suot kiep lyrics")`; `dedupe` giữ 1 trong 3 biến thể và trả `Rejection(reason="duplicate")`, `seen_ids` loại video đã gặp ở lần tìm trước; hai bài khác nhau nhưng tiêu đề ngắn giống một phần (vd "Hạ" và "Hạ Trắng") **không** bị gộp; `score` đơn điệu (nhiều view hơn → điểm không thấp hơn, có phụ đề → cao hơn), nằm trong 0..100, tổng `score_parts` khớp điểm, không chia cho 0 khi `views=0`/`None`; `rank` rỗng → `warnings` có giải thích; sắp xếp ổn định, kết quả tất định (cùng điểm → theo `id`).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `rank.py`** (hàm thuần, không I/O). Độ phức tạp loại trùng gần O(n²) chấp nhận được vì n ≤ vài trăm; chuẩn hoá một lần mỗi video.
- [ ] **Step 4: Test + full suite → PASS.**
- [ ] **Step 5: Commit** — `feat(d5): filters, dedupe and scoring for discovered videos`.

### Task 4: Kho SQLite + dịch vụ điều phối (`store`, `service`)

**Files:**
- Create: `autoclip_vn/discover/store.py`, `autoclip_vn/discover/service.py`, `tests/test_discover_service.py`
- Modify: `autoclip_vn/studio/db.py` (gọi `discover.store.ensure_schema(_conn)` trong `conn()` cạnh `_ensure_sched_schema`)

**Interfaces:**
- Consumes: `expand.expand_keywords`, `search.Searcher`, `rank.rank`, `studio.db.create/list_jobs`, `studio.validate.check_source`, `concepts.registry.get`.
- Produces (`store.py`): `ensure_schema(conn)` tạo `discoveries(id, topic, source_url, keywords TEXT json, keyword_source TEXT, filters TEXT json, created REAL, warnings TEXT json, status TEXT)` và `candidates(id, discovery_id, video_id, url, title, uploader, channel, license, duration, views, likes, has_subs, lang, score, score_parts TEXT json, status TEXT DEFAULT 'pending', reason TEXT, job_id INTEGER, decided REAL, UNIQUE(discovery_id, video_id))`; index theo `(discovery_id,status)` và `video_id`. Hàm: `create_discovery(...) -> int`, `add_candidates(did: int, rows: list[dict]) -> int`, `get_discovery(did) -> dict | None` (kèm candidates), `list_discoveries(limit=50) -> list[dict]`, `set_status(did: int, candidate_ids: list[int], status: Status, reason: str = "") -> int`, `seen_video_ids() -> set[str]`, `seen_titles() -> set[str]` (mọi ứng viên mọi lần tìm, kể cả `rejected`), `delete_discovery(did)`.
- Produces (`service.py`):
  - `discover(topic: str | None = None, url: str | None = None, *, searcher: Searcher, chat: ChatFn | None = None, filters: Filters | None = None, per_query: int = PER_QUERY, max_items: int = 50, sleep: Callable[[float], None] = time.sleep) -> dict` (đúng một trong `topic`/`url`; trả `{"id", "keywords", "keyword_source", "candidates": [...], "rejected_count": {lý do: số}, "warnings", "errors"}`; truy vấn tuần tự có `QUERY_GAP` nghỉ; `SearchError` từng truy vấn gom vào `errors` và tiếp tục; **mọi truy vấn lỗi** → discovery được lưu với `status="failed"` và `warnings` tiếng Việt, không ném lỗi trừ `ValueError` đầu vào; ứng viên đã có trong `seen_video_ids()` bị bỏ với `reason="seen_before"`; video đã có job `done/queued/running` cùng `source` (khớp URL) gắn `already_used=True` và không đưa vào `pending`).
  - `approve(did: int, candidate_ids: list[int], kind: str, options: dict | None = None) -> dict` → `{"job_ids": [...], "batch", "skipped": [{"id", "reason"}]}`: kiểm `registry.get(kind)` (lạ → ValueError; `needs_second_source` → ValueError "concept cần hai nguồn, không dùng được cho duyệt hàng loạt"), `clean_options`, `check_source(url)`, ≤ 50 ứng viên, chỉ ứng viên `pending` thuộc đúng `did`; chuyển `approved` + ghi `job_id` **trong cùng giao dịch** với `db.create` (không tạo job trùng khi gọi lại: ứng viên đã `approved` vào `skipped`); `batch` chung `uuid4().hex[:8]` nếu >1.
  - `reject(did: int, candidate_ids: list[int]) -> int`.

- [ ] **Step 1: Viết test** (SQLite tạm như fixture `client` của `tests/test_studio.py`; `FakeSearcher`): (a) chủ đề → 5 video có 1 trùng id, 1 quá dài, 1 riêng tư → 2 hoặc 3 ứng viên `pending` đúng thứ tự điểm, `rejected_count` đúng; (b) chạy lại cùng chủ đề → không tạo ứng viên mới cho các id đã có, `warnings` nói "đã thấy ở lần tìm trước"; (c) kết quả rỗng → `candidates==[]`, `warnings` không rỗng, discovery vẫn lưu; (d) một truy vấn `SearchError("rate_limited")`, truy vấn khác thành công → có kết quả + `errors[0].kind=="rate_limited"`; mọi truy vấn lỗi → `status=="failed"`; (e) `url` playlist qua `searcher.expand_url`, `max_items` tôn trọng; (f) `approve` hai ứng viên → hai job `queued` đúng `kind`, `options`, cùng `batch`; gọi lại → `skipped`; ứng viên của discovery khác/id lạ → `skipped`; `kind="compare"` → ValueError; tuỳ chọn lạ → ValueError; **chưa gọi `approve` thì `db.list_jobs()` rỗng** (khẳng định "không tự dựng"); (g) ứng viên đã có job cùng URL → `already_used`, không vào `pending`; (h) `sleep` giả được gọi giữa các truy vấn, không ngủ thật.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `store.py`, `service.py`, nối `ensure_schema`.** Dùng `db._lock`/`db.conn()` (cùng kết nối, `RLock`) để job tạo và cập nhật ứng viên nguyên tử; `keywords/filters` lưu JSON (không lưu khoá API/URL LLM). Ghi `keyword_source` nhưng đã cắt/làm sạch.
- [ ] **Step 4: Test + full suite → PASS** (test studio cũ không đổi).
- [ ] **Step 5: Commit** — `feat(d5): discovery store and service (discover/approve/reject)`.

### Task 5: API, CLI và tab Studio "Tìm nguồn"

**Files:**
- Modify: `autoclip_vn/studio/app.py` (endpoint), `autoclip_vn/cli.py` (nhóm lệnh `discover`), `autoclip_vn/studio/static/index.html` (tab mới), `README.md` (mục ngắn)
- Create: `tests/test_discover_api.py`

**Interfaces:**
- Consumes: `service.discover/approve/reject`, `store.get_discovery/list_discoveries/delete_discovery`, `search.YtDlpSearcher`, `expand.openai_chat`.
- Produces (API, đều sau middleware `guard` hiện có):
  - `POST /api/discover` body `{"topic"?: str, "url"?: str, "filters"?: {min_dur,max_dur,need_subs,min_views,min_like_ratio,lang}, "max_items"?: int}` → `service.discover` chạy trong `anyio.to_thread` / `run_in_threadpool`, trả kết quả; `422` khi thiếu/cả hai `topic`+`url`, URL không phải YouTube playlist/kênh/video hợp lệ (`https://` only, chặn `file:`/`localhost`/IP nội bộ — tái dùng `check_source` cho URL, thêm kiểm host), `filters` ngoài khoảng.
  - `GET /api/discover` (danh sách tóm tắt), `GET /api/discover/{id}` (chi tiết + ứng viên), `DELETE /api/discover/{id}`.
  - `POST /api/discover/{id}/approve` body `{"candidate_ids": [int], "kind": str, "options": {}}` → `{"job_ids","batch","skipped"}`; `POST /api/discover/{id}/reject` body `{"candidate_ids": [int]}`.
  - Searcher thật được tạo qua hàm `app._searcher() -> Searcher` để test ghi đè bằng `monkeypatch` (không mạng).
- Produces (CLI): `autoclip-vn discover "<chủ đề>" [--url URL] [--min-dur N] [--max-dur N] [--need-subs] [--lang vi] [--per-query N] [--limit N] [--json]` in bảng (id ứng viên, điểm, thời lượng, view, phụ đề, kênh/giấy phép, tiêu đề) + cảnh báo, **không** tạo job; `autoclip-vn discover list`, `discover show <id>`, `discover approve <id> --kind chorus --ids 3,4,5 [--opt k=v] --yes` (không có `--yes` thì hỏi xác nhận, in lại số nguồn và nhắc kiểm bản quyền; chạy không tương tác mà thiếu `--yes` → thoát mã 2), `discover reject <id> --ids ...`.
- Produces (UI): tab "Tìm nguồn" (`#tab-discover`): ô chủ đề hoặc URL playlist/kênh, bộ lọc (độ dài, có phụ đề, ngôn ngữ, lượt xem tối thiểu), nút "Tìm"; bảng ứng viên có checkbox, điểm (tooltip `score_parts`), thời lượng, view, phụ đề, kênh + giấy phép, link mở nguồn, nhãn "đã dùng"; chọn concept (từ `/api/concepts`, ẩn concept `needs_second_source`), nút "Duyệt & thêm vào hàng đợi" mở hộp xác nhận nêu số nguồn và ghi chú bản quyền ("Bạn chịu trách nhiệm về quyền sử dụng nội dung của kênh gốc"); nút "Bỏ qua"; danh sách các lần tìm trước.

- [ ] **Step 1: Viết test** `tests/test_discover_api.py` (fixture `client` như `test_studio.py` + `monkeypatch.setattr(appmod, "_searcher", lambda: FakeSearcher(...))`): `POST /api/discover` topic → 200 với `candidates` đã chấm điểm; thiếu cả hai → 422; `url="file:///etc/passwd"`, `http://127.0.0.1/...` → 422; `approve` → 200, `/api/jobs` có job; trước `approve` `/api/jobs` rỗng; `approve` với `kind="compare"` → 422; `candidate_ids` quá 50 → 400; đặt `AUTOCLIP_TOKEN` thì mọi `/api/discover*` đòi mã (401 khi thiếu). CLI: `typer.testing.CliRunner` với searcher giả (monkeypatch `cli._searcher`) → `discover "x" --json` in JSON có `candidates`; `discover approve` thiếu `--yes` ở chế độ không tương tác → mã thoát 2 và không tạo job. Test log: `caplog`/`capsys` không chứa khoá `sk-secret` đã cấu hình trong settings.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài endpoint + CLI.** `CLI` tái dùng `service`, không trùng logic; thông điệp lỗi tiếng Việt qua `typer.BadParameter`.
- [ ] **Step 4: Cài tab Studio** theo mẫu `optField/drawConcepts` hiện có (`esc()` cho mọi chuỗi từ yt-dlp: tiêu đề/kênh là dữ liệu không tin cậy, chống XSS); toast dùng `toast()`. Kiểm tra bằng trình duyệt thật bằng searcher giả (chạy server **cổng khác 8765**, dữ liệu tạm qua `AUTOCLIP_DATA`), chụp màn hình bảng ứng viên và hộp xác nhận.
- [ ] **Step 5: README** thêm mục "Tìm nguồn" (CLI + Studio + lưu ý bản quyền).
- [ ] **Step 6: Full suite → PASS;** commit — `feat(d5): discover API, CLI and Studio tab with explicit approval`.

### Task 6: Nghiệm thu D5

**Files:**
- Create: `docs/superpowers/bench/d5-results.md`, `tests/test_discover_acceptance.py`
- Modify: spec mục 6 (đánh dấu D5 đã nghiệm thu mức nào), `docs/superpowers/plans/2026-12-02-d5-source-discovery.md` không sửa.

- [ ] **Step 1: Nghiệm thu bằng mock (bắt buộc, không mạng)** `tests/test_discover_acceptance.py`: kịch bản đầy đủ với `FakeSearcher` ~40 video gồm: trùng id, bản `lyrics/live/cover` cùng bài, album 2 giờ, video riêng tư, thiếu duration, video không phụ đề, 429 ở một truy vấn; LLM giả trả JSON rác ở lần 1 → `discover` ra danh sách đã loại trùng + điểm giảm dần; tìm lần hai cùng chủ đề không sinh ứng viên trùng; duyệt 3 ứng viên → 3 job `queued` cùng batch (không có job nào trước đó); và đo thời gian thuần CPU của `rank` trên 500 video < 1 s.
- [ ] **Step 2: (Tuỳ chọn) chạy thật nếu có mạng:** `uv run autoclip-vn discover "Hoà Minzy" --per-query 8 --json` và một URL playlist công khai nhỏ (`--limit 10`); không duyệt/dựng gì. Ghi số truy vấn, số trả về, số bị loại theo lý do, số ứng viên, thời gian, và mọi lỗi/giới hạn tốc độ gặp phải. Nếu không có mạng hoặc YouTube chặn ("not a bot"), ghi rõ "không chạy được: <lý do>" — không bịa số liệu.
- [ ] **Step 3: Ghi `docs/superpowers/bench/d5-results.md`** (trung thực): bảng tiêu chí (đã loại trùng ✓/✗, có điểm + giải thích ✓/✗, duyệt trước khi dựng ✓/✗, playlist/kênh ✓/✗, không lộ khoá ✓/✗, chạy được không cần LLM ✓/✗, không cần mạng khi test ✓/✗), số liệu mock, kết quả chạy thật (hoặc lý do bỏ qua), các hạn chế đã biết (yt-dlp có thể thiếu view/like ở chế độ flat; giấy phép thường chỉ biết "Creative Commons" hay "Standard YouTube License"; xếp hạng heuristic, chưa học từ thống kê D6).
- [ ] **Step 4:** `uv run pytest -q` toàn bộ pass; commit — `docs(d5): acceptance results`.

---

## Self-review

- Phủ spec D5: LLM mở rộng từ khoá (T2), yt-dlp/YouTube chỉ metadata (T1), lọc độ dài/chất lượng/phụ đề/ngôn ngữ + loại trùng + chấm điểm (T3), danh sách chờ duyệt lưu SQLite với `pending/approved/rejected` (T4), nhận playlist/kênh (T1 `expand_url`, T4 `url`, T5), duyệt trước khi dựng hàng loạt + CLI/API/UI (T4–T5), nghiệm thu mock + tuỳ chọn thật (T6).
- Review Focus được phủ: rỗng (T3/T4/T6), trùng/không phải nhạc (T3), lỗi yt-dlp/429 (T1/T4), video dài/thiếu duration (T3), riêng tư/giới hạn tuổi (T1/T3), trùng giữa các lần tìm (T4), JSON rác (T2/T6), duyệt an toàn (T4/T5).
- Chữ ký nhất quán: `Video/Searcher/SearchError` định nghĩa ở T1; `Filters/rank` ở T3; `service.discover/approve` ở T4, T5–T6 chỉ dùng.
- Phụ thuộc: T1, T2, T3 độc lập sau khi có `models.Video` (T1 trước); T4 cần cả ba; T5 sau T4; T6 cuối. Không sửa engine/runner/worker; chỉ chạm `studio/db.py` (một dòng `ensure_schema`) và `studio/app.py`/`cli.py`/`index.html`.
- Ngoài phạm vi: tải video, tự động duyệt, gợi ý theo thống kê (D6), cookie/đăng nhập YouTube.
