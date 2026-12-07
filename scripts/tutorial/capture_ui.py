"""Chụp 18 màn hình Studio thật ở kích thước 1600x900 qua Chromium CDP cho video HDSD."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHOTS_DIR = ROOT / "work" / "tutorial" / "ui_shots"


def _find_chromium(override: str = "") -> str:
    if override:
        return override
    for cand in (
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("google-chrome"),
        "/snap/bin/chromium",
        "/usr/bin/chromium",
        "/usr/bin/google-chrome",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    raise RuntimeError("Không tìm thấy Chromium/Chrome để chụp UI. Truyền --chromium <đường dẫn>.")


def _seed_demo_data(base_dir: Path) -> dict[str, int]:
    data_dir = base_dir / "data"
    out_dir = base_dir / "out"
    work_dir = base_dir / "work"
    for d in (data_dir, out_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT))
    os.environ["AUTOCLIP_DATA"] = str(data_dir)
    os.environ["AUTOCLIP_OUT"] = str(out_dir)
    os.environ["AUTOCLIP_WORK"] = str(work_dir)

    from autoclip_vn import ai_usage, brand_kit, settings
    from autoclip_vn.discover import store as disc_store
    from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
    from autoclip_vn.publish import secrets as pub_secrets, store as pub_store
    from autoclip_vn.studio import db

    kits = brand_kit.default_brand_kits()
    settings.save(
        {
            "device": "auto",
            "encoder": "auto",
            "pitch_scan": "vocals",
            "brand": {"name": "NHẠC VIỆT OFFICIAL", "tagline": "ÂM NHẠC • SHOWBIZ • PODCAST"},
            "brand_kits": kits,
            "active_brand_kit": "hormozi-pink",
            "llm": {
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "model": "gemini-2.5-flash",
                "api_key": "AIzaSyDemoTutorialKeyPlaceholder000000",
            },
            "stt": {
                "provider": "api",
                "base_url": "https://api.groq.com/openai/v1",
                "model": "whisper-large-v3-turbo",
                "api_key": "gsk_DemoTutorialKeyPlaceholder000000",
                "language": "vi",
            },
            "automation": {
                "google_sheets_enabled": True,
                "google_sheets_id": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
                "google_sheets_url": "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
                "telegram_enabled": True,
                "telegram_chat_ids": "5828613954",
                "auto_publish_enabled": True,
                "auto_publish_interval_min": 5,
                "daily_discover_enabled": True,
                "daily_discover_hour": 8,
                "daily_discover_minute": 0,
                "daily_discover_topic": "podcast khởi nghiệp việt",
            },
        }
    )

    pub_secrets.save_secret(
        "youtube",
        {
            "client_id": "demo-client-id.apps.googleusercontent.com",
            "refresh_token": "1//demo-refresh-token",
            "account_name": "@NhacVietOfficial",
            "email": "studio@nhacviet-demo.example",
        },
    )
    pub_secrets.save_integration_secret(
        "telegram",
        {
            "bot_token": "999999999:AAFakeDemoBotTokenForScreenshotOnly",
            "bot_username": "AutoClipVN_DemoBot",
        },
    )

    for purpose, prov, model, pt, ct, asec, ms in [
        ("stt", "groq", "whisper-large-v3-turbo", 0, 0, 185.0, 1420),
        ("copy", "gemini", "gemini-2.5-flash", 840, 210, 0.0, 620),
        ("viral_select", "gemini", "gemini-2.5-flash", 2450, 640, 0.0, 1180),
        ("stt", "groq", "whisper-large-v3-turbo", 0, 0, 310.5, 1950),
        ("discover_keywords", "gemini", "gemini-2.5-flash", 320, 95, 0.0, 410),
        ("subtrans", "gemini", "gemini-2.5-flash", 1120, 480, 0.0, 890),
    ]:
        ai_usage.record_usage(
            purpose,
            provider=prov,
            model=model,
            prompt_tokens=pt,
            completion_tokens=ct,
            audio_seconds=asec,
            latency_ms=ms,
            ok=True,
        )

    src_mp4 = work_dir / "demo_source.mp4"
    proj_dir = out_dir / "khong_the_cung_nhau_suot_kiep"
    proj_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#1e1b4b:s=540x960:d=32",
            "-vf",
            "drawbox=x=30:y=120:w=480:h=160:color=#ec4899@0.85:t=fill",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(proj_dir / "video.mp4"),
        ],
        capture_output=True,
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0f172a:s=640x360:d=40",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_mp4),
        ],
        capture_output=True,
        check=True,
    )
    (proj_dir / "caption.txt").write_text(
        "Hoà Minzy live điệp khúc cực cháy! #nhacviet #chorus #hoaminzy #shorts\n",
        encoding="utf-8",
    )
    (proj_dir / "qa.json").write_text(
        json.dumps({"ok": True, "score": 96, "issues": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    (proj_dir / "subs.vi.srt").write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nKhông thể cùng nhau suốt kiếp buồn thương\n",
        encoding="utf-8",
    )
    plan = EditPlan(
        source_path=str(src_mp4),
        duration=30.0,
        layout="fill",
        style="hormozi",
        brand_kit_id="hormozi-pink",
        brand_kit=brand_kit.BrandKit.model_validate(kits[1]),
        brand_kit_fp=brand_kit.brand_kit_fp(kits[1]),
        multi_layout="split",
        brand=Brand(name="NHẠC VIỆT OFFICIAL", tagline="ÂM NHẠC • SHOWBIZ • PODCAST"),
        hook_card=HookCard(dark="Nghe lại vẫn cuốn:", highlight="đoạn này vào là nổi da gà", end=3.2),
        segments=[
            Segment(
                id="s1",
                window=Window(start=2.0, end=17.0, score=0.95),
                title="Đoạn 1: Điệp khúc bùng nổ",
                subtitle="CAO TRÀO • LIVE",
                start=0.0,
                clips=[Clip(id="s1c1", src_in=2.0, src_out=17.0, start=0.0, crop=Crop(mode="face", cx=0.5))],
            ),
            Segment(
                id="s2",
                window=Window(start=20.0, end=35.0, score=0.91),
                title="Đoạn 2: Nốt cao G5",
                subtitle="OUTRO",
                start=15.0,
                clips=[Clip(id="s2c1", src_in=20.0, src_out=35.0, start=15.0, crop=Crop(mode="split", cx=0.25, cx2=0.75))],
            ),
        ],
        lines=[
            LyricLine(text="Không thể cùng nhau suốt kiếp buồn thương", start=0.8, end=5.4),
            LyricLine(text="Đừng buồn vì câu hứa xưa đã phai mờ", start=5.5, end=11.0),
            LyricLine(text="Chạm nốt cao G5 live cực cháy trên sân khấu", start=15.5, end=21.2),
        ],
        caption="Hoà Minzy live điệp khúc cực cháy!",
        hashtags=["nhacviet", "chorus", "hoaminzy", "shorts"],
    )
    (proj_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    j_lib = db.create(
        "chorus",
        "https://www.youtube.com/watch?v=demo1",
        {"brand": "NHẠC VIỆT OFFICIAL", "style": "hormozi", "brand_kit_id": "hormozi-pink"},
        title="Hoà Minzy - Không Thể Cùng Nhau Suốt Kiếp",
    )
    db.update(
        j_lib,
        status="done",
        stage="Hoàn tất",
        progress=1.0,
        out_dir=str(proj_dir),
        result=json.dumps({"video": "video.mp4", "qa_ok": True, "duration": 30.0}),
        finished=time.time() - 420,
    )

    j_viral = db.create(
        "viral_clips",
        "https://www.youtube.com/watch?v=podcast_demo",
        {"style": "hormozi", "brand_kit_id": "hormozi-pink", "multi_layout": "split", "max_clips": 5},
        title="Podcast Khởi Nghiệp Thực Chiến #42 (Full 58 phút)",
    )
    db.update(
        j_viral,
        status="done",
        stage="Chờ duyệt 4 ứng viên",
        progress=1.0,
        result=json.dumps(
            {
                "review_required": True,
                "candidates_count": 4,
                "fallback_source": "",
            },
            ensure_ascii=False,
        ),
        finished=time.time() - 180,
    )
    db.save_clip_candidates(
        j_viral,
        [
            {
                "idx": 0,
                "start": 145.0,
                "end": 187.0,
                "score": 96.0,
                "title": "Sai lầm đốt 500 triệu chạy quảng cáo tháng đầu",
                "reason": "Hook mở đầu đánh thẳng vào nỗi đau mất tiền + nhịp nói cao trào",
                "meta": {"source": "llm", "hook": "Đừng bao giờ chi tiền ads trước khi có 10 khách tự tìm đến!"},
            },
            {
                "idx": 1,
                "start": 812.0,
                "end": 850.0,
                "score": 92.0,
                "title": "Công thức giữ chân khách hàng quay lại lần 3",
                "reason": "Ví dụ thực tế ngắn gọn 38s, phù hợp tỷ lệ Split-screen 2 diễn giả",
                "meta": {"source": "llm", "hook": "Khách mua lần đầu là quảng cáo, mua lần 3 mới là lợi nhuận."},
            },
            {
                "idx": 2,
                "start": 1490.0,
                "end": 1525.0,
                "score": 87.0,
                "title": "Tại sao gọi vốn sớm dễ mất quyền kiểm soát?",
                "reason": "Tranh luận đối đáp sắc bén giữa host và khách mời",
                "meta": {"source": "llm", "hook": "Nhận tiền đầu tư sớm không phải lúc nào cũng là tin vui."},
            },
            {
                "idx": 3,
                "start": 2110.0,
                "end": 2158.0,
                "score": 81.0,
                "title": "3 chỉ số phải xem mỗi sáng trước khi mở cửa hàng",
                "reason": "Checklist hành động thực chiến, dễ lưu về xem lại",
                "meta": {"source": "llm", "hook": "Chỉ cần nhìn đúng 3 con số này mỗi sáng 5 phút."},
            },
        ],
    )

    j_run = db.create(
        "lyricvideo",
        "ytsearch1:Nàng Thơ Hoàng Dũng",
        {"brand": "NHẠC VIỆT OFFICIAL"},
        title="Hoàng Dũng - Nàng Thơ (Lyric Karaoke)",
    )
    db.update(j_run, status="running", stage="Nhận lời tiếng Việt (Groq Free STT)", progress=0.68)

    db.create(
        "notcao",
        "https://www.youtube.com/watch?v=demo3",
        {"brand": "NHẠC VIỆT OFFICIAL"},
        title="Trung Quân Idol - Đo Nốt Cao Live Concert",
    )

    did = disc_store.create_discovery(
        topic="podcast khởi nghiệp việt",
        source_url="",
        keywords=["podcast khởi nghiệp thực chiến", "bài học kinh doanh việt"],
        keyword_source="llm",
        filters={"min_duration": 600, "max_duration": 5400, "content_type": "podcast"},
        warnings=[],
    )
    disc_store.add_candidates(
        did,
        [
            {
                "video_id": "v_pod_1",
                "url": "https://www.youtube.com/watch?v=v_pod_1",
                "title": "Podcast Khởi Nghiệp #42: Từ 0 đến 100 đơn/ngày không tốn phí Ads",
                "channel": "Founder Talk VN",
                "duration": 3480,
                "views": 1850000,
                "has_subs": True,
                "lang": "vi",
                "score": 95.0,
                "score_parts": {"views": 30, "subs": 25, "duration": 20, "keyword": 20},
            },
            {
                "video_id": "v_pod_2",
                "url": "https://www.youtube.com/watch?v=v_pod_2",
                "title": "Đối thoại 2 Founder: Sai lầm chia cổ phần & gọi vốn vòng Seed",
                "channel": "Startup 360",
                "duration": 2940,
                "views": 1120000,
                "has_subs": True,
                "lang": "vi",
                "score": 90.5,
                "score_parts": {"views": 28, "subs": 25, "duration": 19, "keyword": 18.5},
            },
            {
                "video_id": "v_pod_3",
                "url": "https://www.youtube.com/watch?v=v_pod_3",
                "title": "Hỏi đáp trực tiếp: Định giá dịch vụ SaaS tại thị trường Việt Nam",
                "channel": "Product Insider",
                "duration": 2410,
                "views": 640000,
                "has_subs": False,
                "lang": "vi",
                "score": 84.0,
                "score_parts": {"views": 24, "subs": 16, "duration": 22, "keyword": 22},
            },
        ],
    )

    p1 = pub_store.create_post(
        job_id=j_lib,
        platform="youtube",
        title="Hoà Minzy - Không Thể Cùng Nhau Suốt Kiếp #shorts",
        description="Đoạn điệp khúc G5 cực cháy tại concert!",
        hashtags=["nhacviet", "hoaminzy", "chorus", "shorts"],
        scheduled_at=time.time() + 7200,
        category_id="10",
        privacy_status="private",
    )
    with db._lock:
        c = db.conn()
        c.execute(
            "UPDATE posts SET status='scheduled', copyright_ack=1, approved_at=? WHERE id=?",
            (time.time(), p1["id"]),
        )
        c.commit()
    pub_store.create_post(
        job_id=j_lib,
        platform="youtube",
        title="Sai lầm đốt 500 triệu chạy Ads | Podcast #42 #shorts",
        description="Đừng bao giờ chi tiền ads trước khi có 10 khách tự tìm đến!",
        hashtags=["khoinghiep", "kinhdoanh", "podcast", "shorts"],
        category_id="22",
        privacy_status="public",
    )
    pub_store.create_post(
        job_id=j_lib,
        platform="tiktok",
        title="Điệp Khúc G5 Đỉnh Cao Live Stage",
        description="Nghe đoạn điệp khúc nổi da gà",
        hashtags=["nhacviet", "tiktokmusic", "ballad"],
    )

    return {"viral_job_id": j_viral}


def _run_silent_server(base_dir: Path, port: int) -> None:
    os.environ["AUTOCLIP_DATA"] = str(base_dir / "data")
    os.environ["AUTOCLIP_OUT"] = str(base_dir / "out")
    os.environ["AUTOCLIP_WORK"] = str(base_dir / "work")
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from autoclip_vn.studio import app as studio_app

    studio_app.worker.start = lambda: None
    studio_app.worker.stop = lambda: None
    studio_app.integration_manager.start = lambda: None
    studio_app.integration_manager.stop = lambda: None
    studio_app.integration_manager.sync_with_settings = lambda: None
    uvicorn.run(studio_app.app, host="127.0.0.1", port=port, log_level="warning")


async def _capture_all(shots_dir: Path, port: int, cdp_port: int, viral_job_id: int) -> None:
    import websockets

    shots_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2) as r:
                targets = json.loads(r.read().decode("utf-8"))
                pages = [t for t in targets if t.get("type") == "page"]
                if pages:
                    ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
        except Exception:
            await asyncio.sleep(0.25)
    else:
        raise RuntimeError("Không kết nối được tới Chromium CDP")

    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        msg_id = 0

        async def cdp(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            cid = msg_id
            await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
            while True:
                raw = await ws.recv()
                obj = json.loads(raw)
                if obj.get("id") == cid:
                    if "error" in obj:
                        raise RuntimeError(f"CDP error {method}: {obj['error']}")
                    return obj.get("result", {})

        await cdp("Page.enable")
        await cdp("Runtime.enable")
        await cdp(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1600, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )
        await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        await asyncio.sleep(2.4)

        async def js(expr: str):
            wrapped = f"(async () => {{ {expr} }})()"
            r = await cdp("Runtime.evaluate", {"expression": wrapped, "awaitPromise": True, "returnByValue": True})
            if "exceptionDetails" in r:
                raise RuntimeError(f"JS error: {r['exceptionDetails']}")
            return r.get("result", {}).get("value")

        async def snap(filename: str, delay: float = 0.7) -> None:
            await asyncio.sleep(delay)
            res = await cdp("Page.captureScreenshot", {"format": "png"})
            (shots_dir / filename).write_bytes(base64.b64decode(res["data"]))
            print("Captured:", filename)

        async def scroll_to(sel: str, pad: int = 74) -> None:
            await js(f"""
                const el = document.querySelector({json.dumps(sel)});
                if (el) {{
                    const y = el.getBoundingClientRect().top + window.scrollY - {pad};
                    window.scrollTo({{ top: Math.max(0, y), behavior: 'instant' }});
                }}
            """)

        await js("document.querySelector('[data-tab=\"create\"]').click(); window.scrollTo(0, 0);")
        await snap("ui_create.png")

        await js("""
            if (typeof pickConcept === 'function') pickConcept('viral_clips');
            const src = document.querySelector('#sources');
            if (src) src.value = 'https://www.youtube.com/watch?v=podcast_demo';
            const acc = document.querySelector('#opts .acc');
            if (acc && !acc.classList.contains('open')) acc.querySelector('.acc-hd')?.click();
            const ml = document.querySelector('#o_multi_layout');
            if (ml) ml.value = 'split';
            const bk = document.querySelector('#o_brand_kit_id');
            if (bk) bk.value = 'hormozi-pink';
        """)
        await scroll_to("#opts", pad=74)
        await snap("ui_create_viral.png")

        await js("document.querySelector('[data-tab=\"discover\"]').click(); await loadDiscover(); window.scrollTo(0, 0);")
        await snap("ui_discover.png")

        await js("document.querySelector('[data-tab=\"queue\"]').click(); await loadJobs(); window.scrollTo(0, 0);")
        await snap("ui_queue.png")

        await js(f"if (typeof openCandidatesModal === 'function') openCandidatesModal({viral_job_id});")
        for _ in range(25):
            ready = await js("return !!document.querySelector('#dlg_box .cand-chk, #dlg_box input[type=\"checkbox\"]');")
            if ready:
                break
            await asyncio.sleep(0.25)
        await snap("ui_candidates_modal.png", delay=0.5)
        await js("document.querySelector('#dlg_modal .dlg-x, #dlg_close')?.click(); document.querySelector('#dlg_modal')?.classList.remove('on');")

        await js("document.querySelector('[data-tab=\"library\"]').click(); await loadLib(); window.scrollTo(0, 0);")
        await snap("ui_library.png")

        await js("if (lib && lib.length) await openEditor(lib[0].id);")
        await snap("ui_editor.png", delay=1.2)
        await js("await closeEditor();")

        await js("document.querySelector('[data-tab=\"publish\"]').click(); await loadPublish(); window.scrollTo(0, 0);")
        await snap("ui_publish.png")
        await js("document.querySelector('#pub_body')?.closest('.card')?.scrollIntoView({block: 'end', behavior: 'instant'});")
        await snap("ui_publish_table.png")

        await js("document.querySelector('[data-tab=\"settings\"]').click(); await loadSettings(); window.scrollTo(0, 0);")
        await snap("ui_settings_top.png", delay=1.0)

        await js("if (typeof openDoctorModal === 'function') openDoctorModal();")
        await snap("ui_doctor_modal.png", delay=2.4)
        await js("document.querySelector('#dlg_modal .dlg-x, #dlg_close')?.click(); document.querySelector('#dlg_modal')?.classList.remove('on');")

        await js("""
            const sb = document.querySelector('#savebar');
            if (sb) sb.style.display = 'none';
            const card = document.querySelector('#llm_preset')?.closest('.grid');
            if (card) card.scrollIntoView({block: 'start', behavior: 'instant'});
            window.scrollBy(0, -14);
        """)
        await snap("ui_settings_api_models.png")

        await scroll_to("#brandkit_card", pad=74)
        await snap("ui_settings_brandkit.png")

        await js("if (typeof loadAiUsage === 'function') await loadAiUsage();")
        await scroll_to("#ai_usage_card", pad=74)
        await snap("ui_settings_ai_usage.png")

        await scroll_to("#rg_card", pad=74)
        await snap("ui_settings_remote_gpu.png")

        await scroll_to("#addons_card", pad=74)
        await snap("ui_settings_addons.png")

        await js("const sb = document.querySelector('#savebar'); if (sb) sb.style.display = '';")
        await js("""
            const el = document.querySelector('#int_google_block')?.closest('.card');
            if (el) {
                const y = el.getBoundingClientRect().top + window.scrollY - 74;
                window.scrollTo({ top: Math.max(0, y), behavior: 'instant' });
            }
        """)
        await snap("ui_settings_integrations.png")

        await scroll_to("#wh_card", pad=74)
        await snap("ui_settings_webhooks.png")


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "--serve":
        _run_silent_server(Path(sys.argv[2]), int(sys.argv[3]))
        return

    ap = argparse.ArgumentParser(description="Chụp 18 màn hình AutoClip Studio bằng Chromium CDP.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_SHOTS_DIR, help="Thư mục lưu ảnh chụp PNG")
    ap.add_argument("--port", type=int, default=18799, help="Cổng server Studio demo")
    ap.add_argument("--cdp-port", type=int, default=19222, help="Cổng Chrome DevTools Protocol")
    ap.add_argument("--chromium", default="", help="Đường dẫn Chromium/Chrome tuỳ chọn")
    args = ap.parse_args()

    chromium_bin = _find_chromium(args.chromium)
    tmp_root = Path(tempfile.mkdtemp(prefix="ac_tut_"))
    srv = None
    chr_proc = None
    try:
        info = _seed_demo_data(tmp_root)
        srv = subprocess.Popen(
            [sys.executable, __file__, "--serve", str(tmp_root), str(args.port)],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("Studio demo server không khởi động được")

        chr_profile = tmp_root / "chr_profile"
        chr_profile.mkdir()
        chr_proc = subprocess.Popen(
            [
                chromium_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--window-size=1600,900",
                f"--user-data-dir={chr_profile}",
                f"--remote-debugging-port={args.cdp_port}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        asyncio.run(_capture_all(args.out_dir, args.port, args.cdp_port, info["viral_job_id"]))
    finally:
        for p in (chr_proc, srv):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
