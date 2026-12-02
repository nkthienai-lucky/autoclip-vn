# D4 Âm thanh và nội dung — Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm cho mọi concept dựng video: nhạc nền có giấy phép + ducking theo giọng, lồng tiếng AI qua TTS cấu hình được (kèm ghi chú "giọng AI"), dịch phụ đề bằng LLM thành nhiều track giữ nguyên thời gian, và loudnorm hai lượt về −14 LUFS ±1 LU (QA siết theo).

**Architecture:** Một bước hậu kỳ âm thanh dùng chung `audio_final` (module `autoclip_vn/audiomix.py`) chạy sau `render`, trước `qa`: trích audio của video đã render, trộn (giọng gốc + lồng tiếng + nhạc nền ducking bằng `sidechaincompress`), loudnorm hai lượt rồi ghép lại với `-c:v copy` (không encode lại hình). Thư viện nhạc (`musiclib.py`), TTS (`tts.py`) và dịch phụ đề (`subtrans.py`) là module độc lập, tiêm được stub. Tuỳ chọn khai báo bằng `OptionSpec` dùng chung (`concepts/_audio_opts.py`) để registry, form Studio, API và CLI cùng đọc một nguồn. Mọi lỗi của nhạc/TTS/dịch đều hạ cấp thành cảnh báo trong `result["warnings"]`, không làm hỏng job.

**Tech Stack:** Python 3.12, uv, pytest, ffmpeg (`sidechaincompress`, `loudnorm`, `alimiter`), pysubs2, httpx, pydantic; TTS cục bộ `espeak-ng`/`piper` nếu có; máy chỉ có CPU.

**Spec:** `docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md` mục 6 (D4), mục 9 (rủi ro bản quyền nhạc, chất lượng TTS tiếng Việt, chi phí LLM/TTS) và mục 10 ("Nhạc nền lấy từ thư mục người dùng cấp, không tự tải nhạc").

## Global Constraints

- Test không cần mạng/GPU: nhà cung cấp TTS và LLM luôn tiêm stub; âm thanh test sinh bằng `ffmpeg -f lavfi` (sine/anoisesrc), không commit file media lớn.
- Không tự tải nhạc. Chỉ dùng track có manifest giấy phép; track thiếu manifest bị loại và báo cảnh báo.
- Khoá API/TTS/LLM không bao giờ vào log, `result`, `debug.json`, thông điệp lỗi hay `GET /api/settings` (dùng `settings.public`, thêm `tts.api_key` vào `SECRET_PATHS`).
- Đầu ra vẫn 1080×1920; âm thanh −14 LUFS ±1 LU, true peak ≤ −1,0 dBFS; `qa.check` phải ok.
- Cache theo `Store`: khoá chứa version + tham số; bản dịch và file TTS cache theo hash(văn bản, ngôn ngữ, giọng, nhà cung cấp, model); không cache kết quả lỗi/rỗng.
- Văn bản giao diện/log tiếng Việt; tên kind/option ASCII thường; mã ngôn ngữ theo BCP-47 rút gọn (`vi`, `en`, `ja`, `ar`...).
- Không đổi hành vi khi người dùng không bật gì: video cũ chỉ khác ở chỗ loudnorm hai lượt; toàn bộ test hiện có vẫn pass (sửa các test khẳng định ngưỡng 2 LU).
- Mọi khả năng có đủ: option trong registry/form, API, CLI.

## Review Focus

- Thư mục nhạc rỗng / không tồn tại / mọi track thiếu manifest: video vẫn ra không nhạc, cảnh báo rõ, job không lỗi.
- Nhạc ngắn hơn clip (lặp + crossfade, fade-out cuối) và dài hơn clip (cắt + fade); nhạc có tiếng ồn/clip sẵn.
- TTS lỗi (không cài, timeout, HTTP 4xx/5xx, wav rỗng): rơi về nhà cung cấp dự phòng rồi về không lồng tiếng; không crash; không ghi "giọng AI" khi thực tế không dùng TTS.
- LLM dịch mất dòng / thừa dòng / đổi thứ tự / trả JSON hỏng: kiểm số dòng, thử lại, rồi dịch từng dòng, cuối cùng bỏ track ngôn ngữ đó với cảnh báo; thời gian giữ nguyên 100%.
- Phụ đề RTL (Arabic/Hebrew) và CJK: đúng font, không ô vuông; thiếu font thì cảnh báo.
- Clipping sau trộn (nhạc + giọng + TTS cộng dồn): `alimiter` + kiểm true peak sau cùng.
- Khoá bí mật không rò qua log/lỗi/`result`.
- Loudnorm đoạn ngắn/rất im lặng: bước hội tụ không lặp vô hạn.

---

### Task 1: Loudnorm hai lượt + QA ±1 LU + bước `audio_final`

**Files:**
- Create: `autoclip_vn/audiomix.py`, `tests/test_audiomix.py`
- Modify: `autoclip_vn/qa.py`, `autoclip_vn/media.py` (thêm `has_filter`), `autoclip_vn/concepts/_declare.py` (thêm tên giai đoạn), các concept dựng video (`chorus.py`, `notcao.py`, `compare.py`, `toppeaks.py`, `lyricvideo.py`: thêm stage `audio_final`), test cũ có khẳng định ngưỡng LUFS

**Interfaces:**
- Produces:
  - `qa.LUFS_TOL = 1.0`; `qa.check(video, expected_duration, target_lufs=-14.0, lufs_tol=LUFS_TOL) -> dict` (lệch > `lufs_tol` → issue; true peak > −1,0 → issue).
  - `media.has_filter(name: str) -> bool` (cache, đọc `ffmpeg -filters`).
  - `audiomix.measure_loudness(audio: Path, target: float = -14.0, tp: float = -1.5, lra: float = 11) -> dict` (pass 1: chạy `loudnorm=print_format=json`, trả `{"input_i","input_tp","input_lra","input_thresh","target_offset"}` dạng float; ném `FFmpegError` nếu không parse được).
  - `audiomix.finalize(video: Path, out: Path, *, target: float = -14.0, tol: float = 1.0, mix: MixSpec | None = None) -> FinalReport`.
  - `@dataclass FinalReport: lufs: float; true_peak: float; passes: int; warnings: list[str]; music: dict | None; voice: dict | None`.
  - `@dataclass MixSpec: music: MusicPick | None = None; music_db: float = -18.0; voice_wav: Path | None = None; voice_at: float = 0.0` (các kiểu `MusicPick` ở Task 2; ở task này chỉ khai báo `None`).
  - Hằng số `DUCK = dict(threshold=0.03, ratio=10, attack=15, release=350, makeup=1)`.
  - Stage `audio_final` (`Stage("audio_final", audio_final_stage, deps=("render",), res=engine.cpu(2))`), tên stage trong `STAGES` là `"audio_final"` (không số), thêm trước `qa` ở mỗi concept dựng video.

**Thuật toán không hiển nhiên (hội tụ hai lượt):** pass 2 áp `loudnorm=I=T:TP=-1.5:LRA=11:measured_I=…:measured_TP=…:measured_LRA=…:measured_thresh=…:offset=…:linear=true`. Với đoạn ngắn hoặc dải động rộng, loudnorm tự rơi về chế độ động và có thể lệch > `tol`. Sau pass 2 đo lại bằng `ebur128`; nếu |I − T| > `tol` thì tính `gain = T − I`, áp `volume={gain}dB,alimiter=limit=0.84:level=false` (0,84 ≈ −1,5 dBFS) rồi đo lại; tối đa 2 vòng sửa (`passes` ≤ 4), hết vòng vẫn lệch thì ghi cảnh báo, không ném lỗi.

- [ ] **Step 1: Viết test** `tests/test_audiomix.py` (tạo wav sine bằng `ffmpeg lavfi` vào `tmp_path`, ghép thành mp4 đen 3 s bằng `lavfi color`):
  - `test_measure_loudness_parses_json` — sine −30 dBFS → `input_i` ≈ −30 ± 1, đủ 5 khoá.
  - `test_finalize_hits_target_within_1lu` — video 12 s tiếng sine nhỏ (−32 dBFS) → `FinalReport.lufs` trong [−15, −13], `true_peak <= -1.0`, video ra có 1080×1920 nguyên (copy hình: `video_info` khớp), `passes >= 2`.
  - `test_finalize_loud_input_not_clipping` — sine +0 dBFS bão hoà → `true_peak <= -1.0`.
  - `test_finalize_converges_on_short_clip` — clip 3 s → `lufs` trong ±1 hoặc có đúng một cảnh báo; không vòng lặp > 4 pass.
  - `test_qa_tolerance_is_1lu` — `qa.parse_qa_log` giả `I: -12.5 LUFS` → issue (trước đây không); `-13.5` → ok.
  - `test_audio_final_atomic` — `finalize` ghi qua tệp `.part` rồi `os.replace`; ném lỗi giữa chừng không để lại file cụt.
- [ ] **Step 2: Chạy, xác nhận FAIL** — `uv run pytest tests/test_audiomix.py -q` → ImportError.
- [ ] **Step 3: Cài `media.has_filter`, `audiomix.measure_loudness/finalize`** (trích audio PCM 48 kHz stereo bằng `ffmpeg -vn`; pass 1; pass 2; vòng sửa; `ffmpeg -i video -i audio -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -ar 48000 -movflags +faststart` ghi `.part` rồi đổi tên). Đổi `qa.check` sang ngưỡng 1,0 và thêm true peak −1,0; giữ nguyên các issue khác.
- [ ] **Step 4: Thêm stage `audio_final`** vào `build_graph` của năm concept dựng video, đọc `video` từ `ctx.results["render"]`, ghi đè `video.mp4` (qua file tạm), trả `{"video": Path, "report": FinalReport→dict}`; `qa_stage` đọc video từ `audio_final`. Thêm `"audio_final"` vào `stages` của từng concept trong `_declare.py` đúng vị trí (trước tên QA). Trước khi sửa, đọc kỹ `render_stage` của từng concept để lấy đúng khoá kết quả (không giả định).
- [ ] **Step 5: Sửa test cũ** khẳng định ngưỡng 2 LU hoặc đếm stage (`grep -rn "lufs\|STAGES" tests/`); chạy toàn bộ `uv run pytest -q` → PASS.
- [ ] **Step 6: Commit** — `feat(d4): two-pass loudnorm, QA ±1 LU, shared audio_final stage`.

---

### Task 2: Thư viện nhạc nền + manifest giấy phép + ducking

**Files:**
- Create: `autoclip_vn/musiclib.py`, `tests/test_musiclib.py`, `tests/test_music_mix.py`
- Modify: `autoclip_vn/settings.py` (mục `music`), `autoclip_vn/audiomix.py` (nhánh trộn nhạc)

**Interfaces:**
- Settings: `DEFAULTS["music"] = {"dir": "", "volume_db": -18}`; `SPEC["music"] = {"dir": ("str", 1000), "volume_db": ("int", (-40, -6))}`.
- Produces:
  - `@dataclass(frozen=True) class Track: path: Path; title: str; artist: str; license: str; source_url: str; attribution: str; duration: float`.
  - Manifest: mỗi `track.ext` có `track.ext.license.json` hoặc dòng trong `LICENSES.json` của thư mục: `{"file","title","artist","license","source_url","attribution"}`; `license` và `title` bắt buộc không rỗng.
  - `musiclib.scan(dir: str | Path) -> ScanResult` với `ScanResult(tracks: list[Track], rejected: list[tuple[str,str]])` (lý do bằng tiếng Việt: "thiếu giấy phép", "không giải mã được", "ngắn hơn 5 s"); đuôi nhận: `.mp3 .wav .flac .m4a .ogg`; không đệ quy ra ngoài thư mục (từ chối symlink trỏ ra ngoài, tên có `..`).
  - `musiclib.pick(tracks: list[Track], need: float, *, name: str = "", seed: str = "") -> Track | None` (nếu `name` khác rỗng: khớp đúng tên file, không có → `None`; auto: chọn xác định theo `sha1(seed)` trong các track có `duration >= need` ưu tiên, nếu không có thì track dài nhất).
  - `musiclib.manifest_entry(t: Track, used_seconds: float, looped: bool) -> dict` (ghi vào `result["music"]`).
  - `audiomix.MusicPick(track: Track, looped: bool)`; filtergraph trong `finalize` khi `mix.music`:
    ```
    [0:a]asplit=3[o1][o2][o3]  # (bus giọng) ; nhạc: [1:a]aloop=loop=-1:size=2147483647,atrim=0:D,
    afade=t=in:d=1.5,afade=t=out:st=D-2.5:d=2.5,volume={music_db}dB[mus]
    [mus][sc]sidechaincompress=threshold=0.03:ratio=10:attack=15:release=350:makeup=1[duck]
    [voice][duck]amix=inputs=2:normalize=0,alimiter=limit=0.84:level=false
    ```
    Track ngắn hơn clip: lặp bằng `aloop` kèm `acrossfade` 1 s ở điểm nối (dựng bằng `atrim` hai phần) — ghi `looped=True` vào manifest.

- [ ] **Step 1: Viết test** `tests/test_musiclib.py`: thư mục không tồn tại/rỗng → `ScanResult` rỗng, không ném lỗi; track có manifest hợp lệ → vào `tracks`; thiếu `license` → `rejected` với lý do; manifest hỏng JSON → rejected, các track khác vẫn dùng; `pick` xác định theo seed, `name` lạ → `None`; symlink ra ngoài thư mục bị từ chối; chuỗi tên có `../` bị từ chối.
- [ ] **Step 2: Viết test** `tests/test_music_mix.py` (nhạc = sine hai tông/noise tạo bằng lavfi; giọng = sine ngắt quãng, 12 s):
  - `test_music_ducks_under_voice` — RMS nhạc trong đoạn có giọng thấp hơn đoạn im ≥ 8 dB (đo bằng `astats` trên hai đoạn của bản trộn trừ giọng, hoặc render hai nhánh riêng).
  - `test_music_shorter_than_clip_loops` — nhạc 4 s, clip 12 s → `manifest["looped"] is True`, bản trộn không có khoảng im > 0,5 s ở phần nhạc (`silencedetect`).
  - `test_music_longer_than_clip_fades_out` — nhạc 60 s, clip 12 s → mẫu cuối < −40 dBFS và `duration` clip không đổi.
  - `test_mix_no_clipping` — nhạc +0 dBFS + giọng +0 dBFS → `true_peak <= -1.0`.
  - `test_no_tracks_warns_and_continues` — `finalize` với thư mục nhạc rỗng qua helper `audiomix.prepare_music(settings, opts, need, seed) -> tuple[MusicPick | None, list[str]]` trả `(None, ["Không có nhạc nền hợp lệ…"])`, video vẫn ra và loudnorm đạt ±1 LU.
  - `test_music_license_recorded` — `FinalReport.music` chứa `title, artist, license, source_url, attribution, file, used_seconds, looped`.
- [ ] **Step 3: Chạy, xác nhận FAIL.**
- [ ] **Step 4: Cài `musiclib.py`, mở rộng `settings`, nhánh trộn trong `audiomix.finalize`** (kiểm `media.has_filter("sidechaincompress")`; không có → cảnh báo, rơi về `volume` cố định −24 dB: nhạc nền thấp hơn nhưng vẫn có giấy phép/ghi manifest). Giọng làm sidechain là bus (giọng gốc + lồng tiếng).
- [ ] **Step 5: `uv run pytest -q` → PASS.** Kiểm tay: cho 3 bản nhạc CC0 thật vào một thư mục tạm kèm manifest, dựng một video, nghe/ghi số đo.
- [ ] **Step 6: Commit** — `feat(d4): licensed music library with ducking and license manifest`.

---

### Task 3: Lồng tiếng AI qua TTS (nhà cung cấp cắm được) + ghi chú "giọng AI"

**Files:**
- Create: `autoclip_vn/tts.py`, `tests/test_tts.py`
- Modify: `autoclip_vn/settings.py` (mục `tts`, `SECRET_PATHS`, xoá khoá khi đổi `base_url`), `autoclip_vn/audiomix.py` (trộn `voice_wav`), `autoclip_vn/studio/app.py` (`POST /api/tts/test`), `autoclip_vn/cli.py` (`autoclip-vn tts say`)

**Interfaces:**
- Settings: `DEFAULTS["tts"] = {"provider": "off", "voice": "", "model": "", "base_url": "", "api_key": "", "piper_model": "", "fallback": "espeak"}`; `SPEC`: `provider` enum `{off, espeak, piper, api}`, `fallback` enum `{none, espeak}`, `voice/model/piper_model` str ≤ 200, `base_url` url, `api_key` str ≤ 512; `SECRET_PATHS += ("tts.api_key",)`; vòng `for sect in ("llm","stt")` trong `settings.save` thêm `"tts"` (đổi `base_url` mà không gửi khoá mới → xoá khoá cũ).
- Produces:
  - `class TTSProvider(Protocol): name: str; def available(self) -> bool; def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None`  (ném `TTSError` khi lỗi; `out_wav` WAV mono ≥ 22,05 kHz).
  - `class TTSError(RuntimeError)`; thông điệp đã qua `redact`.
  - `EspeakProvider` (`espeak-ng -v {lang} -w out`), `PiperProvider` (`piper --model {piper_model} --output_file out` đọc văn bản qua stdin), `OpenAICompatProvider(base_url, api_key, model)` (`POST {base_url}/audio/speech` JSON `{model,input,voice,response_format:"wav"}`, timeout 60 s, kiểm `Content-Type`/độ dài, ghi qua `.part`).
  - `redact(msg: str, secrets: list[str]) -> str` (thay khoá bằng `***`, cũng thay `Bearer …`).
  - `@dataclass TTSResult: wav: Path | None; provider: str | None; seconds: float; fallback_from: str | None; warnings: list[str]; disclosure: str | None`.
  - `AI_VOICE_NOTE = "Giọng AI: lồng tiếng bằng text-to-speech, không phải giọng người thật."`
  - `tts.synthesize(text: str, lang: str, out_dir: Path, cfg: dict, *, providers: list[TTSProvider] | None = None, cache: Store | None = None) -> TTSResult` — không bao giờ ném lỗi; thử nhà cung cấp chính rồi `fallback`; tất cả lỗi → `wav=None`, `disclosure=None`, `warnings=["Lồng tiếng thất bại: …(đã che khoá)"]`.
  - `tts.script_for(mode: str, text: str, copy_card: tuple[str,str]) -> str` (`mode`: `hook` → ghép `card_dark + " " + card_highlight`; `text` → văn bản người dùng; cắt ≤ 600 ký tự; bỏ ký tự điều khiển).
  - Quy tắc ghép: lồng tiếng bắt đầu ở `voice_at = 0,3 s`, kéo/cắt về tối đa `min(duration của thẻ hook, 12 s)` bằng `atempo` ≤ 1,25 (nhanh hơn → cắt kèm cảnh báo); giọng gốc bị hạ −12 dB trong lúc TTS nói (`sidechaincompress` với TTS làm khoá).
  - Ghi chú: khi `wav` được dùng, `caption.txt` thêm dòng `AI_VOICE_NOTE`, `result["disclosure"] = AI_VOICE_NOTE`, `result["voiceover"] = {"provider","seconds","fallback_from","script_sha1"}` (không ghi văn bản khoá, chỉ hash).

- [ ] **Step 1: Viết test** `tests/test_tts.py` (stub provider, không mạng):
  - `test_primary_ok_sets_disclosure` — stub ghi sine 2 s → `TTSResult.wav` tồn tại, `disclosure == AI_VOICE_NOTE`.
  - `test_primary_fail_falls_back` — primary ném `TTSError` → dùng fallback, `fallback_from == "primary"`, có cảnh báo.
  - `test_all_fail_never_raises` — mọi provider ném lỗi (cả `RuntimeError` bất ngờ, `OSError`) → `wav is None`, `disclosure is None`, job tiếp tục.
  - `test_empty_wav_rejected` — provider ghi file 0 byte → coi như lỗi.
  - `test_secret_never_logged` — provider ném lỗi chứa khoá `sk-SECRET`; `caplog` + `TTSResult.warnings` + `str(result)` không chứa `sk-SECRET`; `settings.public` che `tts.api_key`.
  - `test_openai_provider_http_errors` — `httpx.MockTransport` 401/500/timeout/body không phải audio → `TTSError` đã che khoá; 200 hợp lệ → file WAV.
  - `test_unavailable_local_skipped` — `shutil.which` giả trả `None` → `available()` False, bỏ qua không lỗi.
  - `test_script_for_modes` — cắt 600 ký tự, bỏ ký tự điều khiển.
  - `test_voice_mix_ducks_original` — `finalize` với `voice_wav` sine 2 s: RMS giọng gốc trong 2 s đó thấp hơn ≥ 8 dB so với ngoài; loudnorm vẫn ±1 LU; không clip.
  - `test_disclosure_in_caption_and_result` — chạy `audio_final_stage` giả: `caption.txt` chứa `AI_VOICE_NOTE` đúng một lần (chạy lại không nhân đôi).
  - `test_settings_tts_roundtrip` — `settings.save({"tts": {...}})` hợp lệ; `provider="x"` → ValueError; đổi `base_url` không gửi khoá → khoá bị xoá.
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `tts.py`, mở rộng `settings`, nhánh `voice_wav` trong `audiomix.finalize`, `POST /api/tts/test`** (đọc `tts` từ settings, tổng hợp câu mẫu "Xin chào", trả `{ok, provider, seconds, error?}` đã che khoá, không trả audio) và **CLI `autoclip-vn tts say "<text>" [--lang vi] [--out file.wav]`** (in nhà cung cấp dùng + `AI_VOICE_NOTE`).
- [ ] **Step 4: `uv run pytest -q` → PASS.** Kiểm tay: nếu máy có `espeak-ng` tạo lồng tiếng tiếng Việt thật, nghe/ghi chất lượng vào bench (nêu rõ hạn chế theo mục 9 spec); nếu không có, ghi "không cài".
- [ ] **Step 5: Commit** — `feat(d4): pluggable TTS voiceover with fallback, AI-voice disclosure`.

---

### Task 4: Dịch phụ đề bằng LLM, nhiều track, giữ nguyên thời gian

**Files:**
- Create: `autoclip_vn/subtrans.py`, `tests/test_subtrans.py`
- Modify: `autoclip_vn/models.py` (`EditPlan.tracks`), `autoclip_vn/subtitles.py` (font/kiểu theo ngôn ngữ, `build_ass(plan, lang=None)`, `write_srt`), `autoclip_vn/pipeline.py` (`rerender` ghi lại track), `autoclip_vn/config.py` (nếu cần: thư mục font)

**Interfaces:**
- Produces:
  - `models.EditPlan.tracks: dict[str, list[LyricLine]] = {}` (mã ngôn ngữ → dòng đã dịch, cùng `start/end` với `lines`); `EditPlan.burn_lang: str = ""` (rỗng = ngôn ngữ gốc).
  - `subtrans.SUPPORTED: dict[str, str]` (mã → tên: `en, vi, ja, ko, zh, th, id, fr, es, ar, he`, … tối đa 12) và `subtrans.parse_langs(s: str) -> list[str]` (tách theo dấu phẩy, bỏ trùng, ValueError tiếng Việt với mã lạ, tối đa 4 ngôn ngữ).
  - `subtrans.translate_lines(lines: list[LyricLine], src_lang: str, dst_lang: str, cfg: LLMConfig, *, post=None, batch: int = 40) -> TransResult` — `post` là hàm tiêm thay `httpx.post` (stub). `TransResult(lines: list[LyricLine] | None, mode: Literal["batch","per_line","partial","skipped"], warnings: list[str])`.
  - `subtrans.translate_plan(plan, langs: list[str], src_lang: str, cfg, **kw) -> dict[str, TransResult]`.
  - `subtitles.font_for(lang: str) -> FontChoice(name: str, available: bool, rtl: bool)` bảng: mặc định `DejaVu Serif`; `ja/ko/zh` → `Noto Sans CJK` (`JP/KR/SC` theo lang); `ar/he` → `Noto Naskh Arabic`/`Noto Sans Hebrew` hoặc `DejaVu Sans`; `th` → `Noto Sans Thai`; `available` kiểm bằng `fc-list` (cache). Thiếu → cảnh báo, rơi về `DejaVu Sans`.
  - `subtitles.build_ass(plan, lang: str | None = None)` (dùng `plan.tracks[lang]` nếu có, style `Lyric` đổi `fontname`, RTL: giữ nguyên thứ tự logic của chuỗi — libass tự bidi, thêm `{\an5}` căn giữa; không đảo chuỗi thủ công); `subtitles.write_srt(lines, path)`.
  - Tệp sidecar trong `out_dir`: `subs.<lang>.srt` và `subs.<lang>.ass` cho mỗi track thành công, cùng `subs.<src>.srt` cho bản gốc; `result["subtitle_tracks"] = [{"lang","file","mode","burned": bool}]`.

**Thuật toán dịch (số dòng là bất biến):** gửi theo lô JSON `{"lines":[{"i":0,"t":"..."},…]}`, yêu cầu trả `{"lines":[{"i":0,"t":"..."},…]}` và dặn không gộp/tách dòng; nhận về ghép theo `i`, KHÔNG theo thứ tự. Lô hợp lệ khi tập `i` đúng bằng tập yêu cầu và không dòng nào rỗng khi gốc không rỗng. Lô lỗi → thử lại một lần có thông báo thiếu/thừa `i`; vẫn lỗi → dịch từng dòng của lô (mode `per_line`); dòng nào vẫn lỗi giữ nguyên chữ gốc kèm cảnh báo (mode `partial`); lô trả quá 50% dòng gốc → `skipped` (không phát track nửa vời). Thời gian luôn lấy từ `lines` gốc, không bao giờ từ phản hồi LLM. Dòng dịch quá dài (> 1,6× độ dài gốc hoặc > 60 ký tự CJK/80 ký tự khác) bị xuống dòng mềm khi dựng ASS, không đổi thời gian.

- [ ] **Step 1: Viết test** `tests/test_subtrans.py` (stub `post` trả JSON giả, không mạng):
  - `test_translation_preserves_timing_and_count` — 12 dòng → `len(out) == 12`, mọi `start/end` y hệt gốc, text đã dịch.
  - `test_llm_drops_line_retries_then_ok` — lần 1 thiếu `i=5`; lần 2 đủ → mode `batch`, gọi stub đúng 2 lần.
  - `test_llm_extra_and_reordered_lines` — thừa `i=99` và đảo thứ tự → ghép đúng theo `i`, bỏ `i=99`.
  - `test_llm_keeps_failing_per_line_then_partial` — lô luôn thiếu → dịch từng dòng; một dòng lỗi giữ gốc + cảnh báo, mode `partial`.
  - `test_llm_garbage_json_skips_track` — phản hồi không phải JSON → `lines is None`, mode `skipped`, không ném lỗi, track khác vẫn dịch.
  - `test_llm_disabled_skips_all` — `LLMConfig` rỗng → `skipped` với cảnh báo "Chưa cấu hình LLM".
  - `test_empty_source_line_stays_empty`.
  - `test_parse_langs` — hợp lệ/trùng/mã lạ/quá 4.
  - `test_font_for_cjk_rtl_thai` — `ja→CJK`, `ar→rtl True`, thiếu font (stub `fc-list` rỗng) → `available False`, cảnh báo, không ném lỗi.
  - `test_build_ass_track_uses_translated_text_same_timing` — `build_ass(plan, "en")` có cùng số sự kiện/`start/end` với bản gốc.
  - `test_ass_rtl_not_reversed` — chuỗi Arabic xuất ra nguyên thứ tự logic.
  - `test_burn_lang_missing_track_falls_back_to_source` — `burn_lang="ja"` mà dịch lỗi → burn bản gốc + cảnh báo.
  - `test_srt_sidecars_written` — `.srt` đúng định dạng (số thứ tự, `HH:MM:SS,mmm`).
  - `test_translation_cached` — lần hai không gọi stub (khoá cache có model + lang + hash nội dung).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `subtrans.py`, `font_for`, mở rộng `build_ass/write_srt`, trường `EditPlan.tracks/burn_lang`** (mặc định tương thích plan cũ; `plan.json` cũ vẫn load được — thêm test). Bản dịch gửi mỗi lần tối đa 40 dòng, `temperature=0.2`, prompt tiếng Việt yêu cầu giữ tên riêng, không giải thích; dùng `llm_config()`; ghi nhận số token/chi phí ước tính nếu API trả `usage`.
- [ ] **Step 4: `rerender` (`pipeline.py`) dựng lại ASS theo `burn_lang`**; chạy `uv run pytest -q` → PASS (gồm test `rerender` hiện có).
- [ ] **Step 5: Commit** — `feat(d4): LLM subtitle translation with timing-preserving multi-language tracks`.

---

### Task 5: Option dùng chung, nối stage, API, CLI, form Studio

**Files:**
- Create: `autoclip_vn/concepts/_audio_opts.py`, `tests/test_d4_options.py`
- Modify: `autoclip_vn/concepts/_declare.py` (gắn `AUDIO_OPTIONS` + `TRANS_OPTIONS`), `autoclip_vn/concepts/{chorus,notcao,compare,toppeaks,lyricvideo}.py` (`make_opts` nhận khoá mới, stage `translate_subs`/`audio_final` đọc option), `autoclip_vn/studio/validate.py` (hậu kiểm), `autoclip_vn/studio/app.py` (`GET /api/music`, `POST /api/jobs/{id}/translate`), `autoclip_vn/cli.py` (`music list`, `translate`), `autoclip_vn/static/index.html` (mục Cài đặt: nhạc/TTS; form concept sinh từ registry), `docs/` (nếu có tài liệu tuỳ chọn)

**Interfaces:**
- Produces (`_audio_opts.py`, import nhẹ, dùng `OptionSpec`):
  - `AUDIO_OPTIONS = (O("music", "Nhạc nền (từ thư mục có giấy phép)", "bool", False), O("music_track", "Tên file nhạc (để trống = tự chọn)", "str", None, hi=200), O("music_db", "Âm lượng nhạc nền (dB)", "int", None, -40, -6, help="Để trống = theo Cài đặt"), O("voiceover", "Lồng tiếng AI", "enum", "off", choices=("off","hook","text"), help="hook = đọc thẻ hook; text = đọc văn bản bên dưới; sẽ ghi chú 'giọng AI'"), O("voiceover_text", "Văn bản lồng tiếng", "str", None, hi=600), O("voiceover_lang", "Ngôn ngữ lồng tiếng", "enum", "vi", choices=("vi","en")), O("voiceover_voice", "Giọng (tuỳ nhà cung cấp)", "str", None, hi=100))`.
  - `TRANS_OPTIONS = (O("translate_to", "Dịch phụ đề sang (mã, cách nhau bằng dấu phẩy)", "str", None, hi=40, help="Ví dụ: en,ja — tối đa 4 ngôn ngữ"), O("burn_lang", "Ngôn ngữ in lên video", "str", None, hi=8, help="Để trống = ngôn ngữ gốc"))`.
  - Mặc định `AUDIO_OPTIONS` gắn cho cả 6 concept dựng video; `TRANS_OPTIONS` gắn cho concept có `plan.lines` (`chorus`, `single`, `notcao`); các concept khác không hiện (không có lời dòng). Kiểm bằng test để không có option "ma".
  - `_audio_opts.resolve(opts, settings) -> AudioPlan` (gộp option job với `settings["music"]/["tts"]`; `music=False` mặc định → không đụng gì).
  - `validate.clean_options`: sau `registry.validate_options`, gọi `subtrans.parse_langs(translate_to)`, kiểm `burn_lang ∈ translate_to ∪ {"", gốc}`, `music_track` chỉ là tên file (không có `/`, `\`, `..`), `voiceover == "text"` thì `voiceover_text` bắt buộc không rỗng.
  - API: `GET /api/music` → `{"dir","tracks":[Track→dict],"rejected":[{file,reason}]}` (không lộ đường dẫn tuyệt đối ngoài `dir` đã cấu hình); `POST /api/jobs/{id}/translate` body `{"langs":"en,ja","burn":""}` → dịch lại job đã xong từ `plan.json` (chạy qua `rerender`, ghi sidecar, trả `subtitle_tracks`).
  - CLI: `autoclip-vn music list [--dir DIR]` (bảng track + giấy phép + các track bị loại), `autoclip-vn translate <out_dir> --to en,ja [--burn en]`; `autoclip-vn run <kind> <source> --opt music=true --opt voiceover=hook --opt translate_to=en,ja` đã có cơ chế `--opt` từ D2.
  - Giai đoạn mới (`stages` khớp `Stage.name`): `"translate_subs"` (res `Res(net=1)`, deps `("lyrics",)`, chạy trước `subtitles_gfx`; no-op nhanh khi `translate_to` rỗng) và `"voiceover"` (res `Res(net=1)`, deps `("copy_llm",)` hoặc tương đương của concept; no-op khi `voiceover == "off"`); `audio_final` đã có từ Task 1 nay đọc `AudioPlan`.
  - `result` thêm `warnings: list[str]`, `music`, `voiceover`, `disclosure`, `subtitle_tracks`, `loudness: {"lufs","true_peak","passes"}`.

- [ ] **Step 1: Viết test** `tests/test_d4_options.py`:
  - `test_registry_exposes_audio_options` — `/api/concepts` cho `chorus` có `music`, `voiceover`, `translate_to`; `toppeaks` có `music` nhưng không có `translate_to`.
  - `test_unknown_audio_option_rejected`, `test_music_track_traversal_rejected` (`../x.mp3`), `test_translate_to_bad_code`, `test_burn_lang_not_in_tracks`, `test_voiceover_text_required`.
  - `test_default_off_changes_nothing` — job chạy engine stub không bật gì: không có `music/voiceover/disclosure/subtitle_tracks` trong result, `caption.txt` không có ghi chú AI.
  - `test_end_to_end_stubbed_all_on` (dùng `tests/engine_stubs.py` + stub TTS/LLM/thư mục nhạc tạm): result có đủ `music.license`, `disclosure`, `subtitle_tracks` ≥ 2 mục, `loudness.lufs` trong [−15, −13], `qa.ok`.
  - `test_music_requires_dir_warns` — `music=true` mà `settings.music.dir == ""` → job vẫn ok, `warnings` có "Chưa chọn thư mục nhạc".
  - `test_tts_failure_job_still_ok_no_disclosure`.
  - `test_api_music_list_and_translate_endpoint` (FastAPI `TestClient` như `test_studio.py`; cần token nếu có) và `test_cli_music_list`.
  - `test_stages_match` — với mọi concept, `registry.get(k).stages` bằng thứ tự `Stage.name` của `build_graph` (khai báo gồm cả giai đoạn mới).
- [ ] **Step 2: Chạy, xác nhận FAIL.**
- [ ] **Step 3: Cài `_audio_opts.py`, nối `_declare.py`, stage `translate_subs`/`voiceover` vào từng `build_graph`, `validate`, API, CLI.** `translate_subs` ghi `plan.tracks`; `subtitles_gfx_stage` (chorus) dùng `burn_lang`; sidecar `.srt/.ass` ghi ở `out_dir`; `qa_stage` ghi `caption.txt` kèm `AI_VOICE_NOTE` khi `voiceover` được dùng. Hai job cùng nguồn khác tuỳ chọn âm thanh dùng chung cache phân tích (không đổi khoá cache các stage cũ — chỉ stage mới có khoá riêng).
- [ ] **Step 4: Form Studio.** Mục Cài đặt thêm "Nhạc nền" (thư mục, âm lượng, nút "Kiểm tra thư mục" gọi `/api/music`, liệt kê track + giấy phép + track bị loại) và "Lồng tiếng AI" (nhà cung cấp, giọng, model, URL, khoá — hiện `***`, nút "Thử giọng" gọi `/api/tts/test`); form concept tự sinh các option mới từ `/api/concepts`; tab kết quả hiện danh sách track phụ đề (tải `.srt`), khối "Nhạc nền" (giấy phép) và nhãn "Giọng AI". Kiểm bằng trình duyệt thật, chụp màn hình trạng thái đã mở (không dựa chỉ vào test).
- [ ] **Step 5: `uv run pytest -q` → PASS** (số test ≥ trước D4 + test mới).
- [ ] **Step 6: Commit** — `feat(d4): audio/translation options in registry, API, CLI, Studio`.

---

### Task 6: Nghiệm thu D4 và số đo

**Files:**
- Create: `docs/superpowers/bench/d4-results.md`, `autoclip_vn/bench_d4.py` (hoặc mở rộng `bench.py`, chọn cái đã có cấu trúc phù hợp sau khi đọc) — chỉ nếu cần tự động hoá đo LUFS/đo ducking; ưu tiên tái dùng `qa.check`
- Modify: (không sửa code sản phẩm trừ khi nghiệm thu phát hiện lỗi; mỗi lỗi tìm thấy sửa kèm test)

**Interfaces:**
- Consumes: toàn bộ D4; thư mục nhạc thật (≥3 track CC0/CC-BY kèm manifest, do người dùng cấp hoặc đặt tạm ngoài repo — không commit media), LLM thật nếu người dùng đã cấu hình (nếu chưa: dùng stub và ghi rõ trong kết quả là "stub"), TTS cục bộ nếu cài.
- Produces: `docs/superpowers/bench/d4-results.md` gồm các bảng: (a) LUFS/true peak trước (single-pass cũ, lấy từ baseline hoặc chạy `git stash`-free bằng cờ) và sau (two-pass) trên ≥ 3 nguồn khác nhau, mỗi nguồn ở cả 3 cấu hình: không bật gì / nhạc / nhạc+lồng tiếng+dịch; (b) đo ducking (dB giảm của nhạc khi có giọng); (c) thời gian thêm của `audio_final` trên CPU (mục tiêu: < 8 s cho clip 45 s); (d) bảng đối chiếu Review Focus (mỗi dòng một trường hợp và kết quả); (e) nghiệm thu so spec.

- [ ] **Step 1: Chạy bộ kiểm tay** (CPU, cổng 8765 không đụng): ≥ 3 nguồn gồm ≥ 1 bài tiếng Việt có phụ đề và ≥ 1 không có, dựng bằng CLI `autoclip-vn run chorus <src> --opt music=true --opt voiceover=hook --opt translate_to=en,ja --opt burn_lang=en`; ghi `qa.json` (LUFS, true peak) từng video.
- [ ] **Step 2: Chạy từng ca Review Focus bằng tay/test:** thư mục nhạc rỗng; nhạc 3 s trên clip 45 s; nhạc 5 phút; TTS tắt/không cài/khoá sai (xác nhận job `done`, không có `AI_VOICE_NOTE`, cảnh báo đúng); LLM dịch giả mất dòng (stub); phụ đề `ja` và `ar` — chụp khung hình kiểm font, không ô vuông; nhạc +0 dBFS (true peak ≤ −1,0). Xem video thật bằng cách trích khung, nghe đoạn giao giữa lồng tiếng và nhạc.
- [ ] **Step 3: Ghi `d4-results.md`.** Tiêu chí đạt (giữ nguyên ngưỡng spec, nêu cả ca KHÔNG ĐẠT nếu có và đề xuất): mọi video bật hay tắt âm thanh có LUFS trong [−15, −13]; true peak ≤ −1,0; sub dịch cùng số dòng và `start/end` trùng 100% với bản gốc; mọi lỗi nhạc/TTS/LLM chỉ ra cảnh báo; khoá bí mật không xuất hiện trong `data/`, log, `result` (chạy `grep -rn` trên khoá thử); ghi chú rủi ro còn lại (chất lượng TTS tiếng Việt, bản quyền nhạc người dùng cấp, Content ID).
- [ ] **Step 4: Chạy toàn bộ test** — `uv run pytest -q` → PASS; `grep -rn "api_key" data/ out/ 2>/dev/null` không lộ khoá thử.
- [ ] **Step 5: Commit** — `docs(d4): acceptance results`.
