"""Dựng video hướng dẫn sử dụng AutoClip-VN Full HD 1080p MP4 kèm giọng đọc TTS tiếng Việt, SRT và YouTube Chapters."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
SHOWCASE_DIR = SCRIPT_DIR / "assets"
WORK_ROOT = ROOT / "work" / "tutorial"
SHOTS_DIR = WORK_ROOT / "ui_shots"
AUDIO_DIR = WORK_ROOT / "audio"
FRAMES_DIR = WORK_ROOT / "frames"
CLIPS_DIR = WORK_ROOT / "clips"
OUT_DIR = ROOT / "out" / "tutorial"
DOC_SCRIPT_PATH = ROOT / "docs" / "tutorial-script.md"


def _default_version() -> str:
    try:
        sys.path.insert(0, str(ROOT))
        from autoclip_vn import __version__

        return f"v{__version__}"
    except Exception:
        return "v0.4.0"


APP_VERSION = _default_version()


def _pick_font(candidates: tuple[str, ...]) -> str:
    for p in candidates:
        if Path(p).is_file():
            return p
    return candidates[-1]


FONT_EXTRABOLD = _pick_font(
    (str(ROOT / "assets/fonts/BeVietnamPro-ExtraBold.ttf"), str(ROOT / "assets/fonts/BeVietnamPro-Bold.ttf"))
)
FONT_BOLD = str(ROOT / "assets/fonts/BeVietnamPro-Bold.ttf")
FONT_BODY = _pick_font(
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        str(ROOT / "assets/fonts/BeVietnamPro-Bold.ttf"),
    )
)
FONT_BODY_BOLD = _pick_font(
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        str(ROOT / "assets/fonts/BeVietnamPro-Bold.ttf"),
    )
)

VOICE = "vi-VN-NamMinhNeural"
TTS_RATE = "+32%"
BREATH_PAD = 0.25


def fnt(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


@dataclass
class Callout:
    # Coordinates inside 1600x900 live UI screenshot
    x: int
    y: int
    w: int
    h: int
    label: str
    color: str = "#ec4899"
    label_pos: str = "top"  # "top" | "bottom"
    label_x: int | None = None


@dataclass
class Scene:
    sid: str
    chapter_idx: int  # 0..8
    chapter_title: str
    title: str
    subtitle_line: str
    visual_kind: str
    shot_name: str = ""
    callouts: list[Callout] = field(default_factory=list)
    bullets: list[tuple[str, str]] = field(default_factory=list)
    footer_tip: str = ""
    narration: str = ""


CHAPTER_TITLES = [
    "Giới thiệu AutoClip-VN v0.4.0",
    "Trọn bộ 8 Tính năng & Thành phẩm",
    "Cài đặt Native, Lite/Full & Add-ons",
    "Kiểm tra hệ thống 1-Click (Doctor)",
    "Lấy Key Free, Model AI & Chi phí",
    "Brand Kit & 8 Kiểu phụ đề Viral",
    "Quy trình dựng: Viral 1-N & Split-Screen",
    "OAuth Google, Telegram & Đăng YouTube",
    "Tự động hóa MCP Server & Webhooks",
    "Tổng kết Combo 0 đồng v0.4.0",
]

SCENES: list[Scene] = [
    # --- CHƯƠNG 1: Giới thiệu v0.4.0 (0, 1) ---
    Scene(
        sid="01_intro_v04",
        chapter_idx=0,
        chapter_title="1. Giới thiệu AutoClip-VN v0.4.0",
        title="AutoClip-VN v0.4.0: Từ 1 video dài ra hàng loạt Shorts & Reels",
        subtitle_line="Nâng cấp toàn diện cho Kênh Nhạc, Podcast & Review — Cài gọn, AI 0 đồng, Tự động khép kín",
        visual_kind="intro",
        bullets=[
            ("Viral Clips 1-N", "Tự cắt 1 podcast/video dài thành nhiều clip ngắn chấm điểm Virality."),
            ("8 Preset + Brand Kit", "Hormozi, MrBeast Pop, Box Highlight, Podcast Clean, Karaoke Neon..."),
            ("Split-Screen 2 người", "Tự chia đôi khung dọc 9:16 cho podcast/phỏng vấn hai diễn giả."),
            ("Doctor, MCP & Free AI", "Chẩn đoán 1-click, kết nối MCP Server và Groq Free ~2 giờ/ngày."),
        ],
        footer_tip="Phiên bản hướng dẫn: AutoClip-VN v0.4.0 · Giao diện Web Studio 100% tiếng Việt",
        narration=(
            "Chào mừng bạn đến với video hướng dẫn sử dụng chi tiết AutoClip VN phiên bản 0 chấm 4 chấm 0. "
            "So với các bản trước chuyên về cắt ghép nhạc ngắn, bản v0.4.0 nâng cấp toàn diện cho cả kênh âm nhạc, "
            "podcast, talkshow lẫn video kiến thức: cắt một video dài thành nhiều clip viral, chia đôi khung hình cho hai người nói, "
            "tám kiểu phụ đề theo Brand Kit đồng bộ thương hiệu, kiểm tra sức khỏe hệ thống Doctor một chạm và tích hợp sẵn MCP Server. "
            "Trong khoảng mười một phút tới, chúng ta sẽ đi từng bước cụ thể từ lúc tải bộ cài native, chọn gói, lấy key miễn phí, "
            "dựng clip và hẹn giờ tự đăng lên YouTube."
        ),
    ),
    Scene(
        sid="02_studio_overview",
        chapter_idx=0,
        chapter_title="1. Giới thiệu AutoClip-VN v0.4.0",
        title="Toàn cảnh AutoClip Studio: 6 Tab điều hướng & 8 Kiểu dựng video",
        subtitle_line="Mở trình duyệt tại http://127.0.0.1:8765 — chạy cục bộ, bảo mật API Key tuyệt đối",
        visual_kind="ui",
        shot_name="ui_create.png",
        callouts=[
            Callout(225, 8, 760, 48, "1. Thanh 6 Tab: Tạo mới · Tìm nguồn · Hàng đợi · Thư viện · Đăng & Lịch · Cài đặt", "#38bdf8"),
            Callout(195, 178, 300, 565, "2. Cột chọn 8 kiểu video (gồm cả Viral 1-N)", "#ec4899"),
            Callout(505, 178, 900, 415, "3. Dán link YouTube/TikTok, ytsearch1:, hoặc kéo thả file & .srt", "#22c55e"),
        ],
        bullets=[
            ("Tạo mới (8 kiểu)", "Hai đoạn ghép, Đo nốt cao, Lyric video và Cắt nhiều clip viral (1→N)."),
            ("Tìm nguồn YouTube", "Quét nhanh theo chủ đề Âm nhạc / Podcast / Tổng hợp và chấm điểm tự động."),
            ("Hàng đợi & Duyệt clip", "Theo dõi tiến độ thời gian thực, xem log chi tiết và duyệt danh sách clip."),
            ("Thư viện · Đăng · Cài đặt", "Chỉnh timeline đa tỉ lệ, xuất ZIP, OAuth YouTube, Add-ons & Brand Kit."),
        ],
        footer_tip="Mọi dữ liệu, token và file dựng nằm gọn trên máy của bạn tại cổng 8765",
        narration=(
            "Khi mở AutoClip Studio trên trình duyệt tại địa chỉ 127.0.0.1 cổng 8765, bạn sẽ thấy sáu tab chính ở thanh trên cùng: "
            "Tạo mới, Tìm nguồn, Hàng đợi, Thư viện, Đăng và Lịch, và Cài đặt. Ở bên trái màn hình Tạo mới là danh sách tám kiểu video, "
            "từ cắt điệp khúc, đo nốt cao trực quan, karaoke từng từ, cho đến tính năng mới cắt nhiều clip viral một thành N. "
            "Bên phải là ô nhập link YouTube, từ khoá tìm kiếm nhanh hoặc kéo thả file trực tiếp từ máy tính."
        ),
    ),

    # --- CHƯƠNG 2: Trọn bộ 8 Tính năng & Thành phẩm (chapter_idx=1) ---
    Scene(
        sid="f01_features_music",
        chapter_idx=1,
        chapter_title="2. Trọn bộ 8 Tính năng & Thành phẩm",
        title="Tính năng Kênh Âm nhạc (1-3): Hai đoạn ghép, Một đoạn hay & Lyric Video",
        subtitle_line="Ảnh thành phẩm 9:16 xuất trực tiếp từ AutoClip-VN — bám mặt mượt, Hook card & karaoke từng từ",
        visual_kind="showcase_music",
        bullets=[
            ("1. Hai đoạn ghép (Chorus)", "Cắt 2 điệp khúc đầu + cuối, tiêu đề riêng mỗi phần kèm Hook card 5 giây."),
            ("2. Một đoạn hay (Single)", "Chọn 1 cao trào đắt giá nhất bài với phụ đề karaoke từng từ gọn đẹp."),
            ("3. Lyric Video", "Nền động đập theo beat + sóng âm + chữ karaoke chạy khớp từng âm tiết gốc."),
            ("Bám mặt & Nền Fill/Stack", "Tự bám mặt bằng YuNet ONNX + chọn nền tràn khung 9:16 hoặc khung blur."),
        ],
        footer_tip="Mọi chế độ nhạc đều hỗ trợ tự tìm lời, ghép nhạc nền & xuất đa tỉ lệ",
        narration=(
            "Trước khi đi vào cài đặt, hãy cùng xem toàn bộ tám tính năng cốt lõi mà AutoClip VN mang lại. "
            "Nhóm đầu tiên dành cho kênh âm nhạc với ba chế độ phổ biến nhất: "
            "Thứ nhất là Hai đoạn ghép Chorus, tự động tìm hai đoạn điệp khúc hay nhất đầu và cuối bài, "
            "gắn thẻ Hook năm giây mở đầu, bám theo khuôn mặt ca sĩ và gắn phụ đề karaoke từng từ. "
            "Thứ hai là Một đoạn hay nhất Single, cô đọng đúng một đoạn cao trào ngắn gọn để tối ưu tỉ lệ xem hết video. "
            "Thứ ba là Lyric Video, tự tạo nền chuyển động đập theo nhịp beat kèm sóng âm và chữ chạy karaoke trên âm thanh gốc."
        ),
    ),
    Scene(
        sid="f02_features_vocal",
        chapter_idx=1,
        chapter_title="2. Trọn bộ 8 Tính năng & Thành phẩm",
        title="Tính năng Phân tích Giọng hát (4-6): Đo nốt cao, So sánh 2 giọng & Top cao trào",
        subtitle_line="Tách giọng sạch bằng UVR-MDX-NET & đo cao độ Swift-F0 — hiển thị biểu đồ nốt nhạc trực tiếp",
        visual_kind="showcase_vocal",
        bullets=[
            ("4. Đo nốt cao (Notcao)", "Video ca sĩ nửa trên + đồ thị piano nửa dưới, báo đỉnh cao & thời gian giữ hơi."),
            ("5. So sánh 2 giọng (Compare)", "Đặt 2 bản hát cùng bài cạnh nhau với 2 đường cao độ xanh/đỏ đối đầu trực tiếp."),
            ("6. Top cao trào (Toppeaks)", "Tự bắt những nốt đắt giá nhất trong bài hát rồi ghép đếm ngược từ Top #3 lên #1."),
            ("Độ chính xác cao", "Kết hợp UVR-MDX-NET tách bỏ nhạc nền trước khi đo giúp loại nhiễu nốt giả."),
        ],
        footer_tip="Đây là chuỗi tính năng độc quyền thu hút hàng triệu lượt xem trên các kênh review giọng hát",
        narration=(
            "Nhóm thứ hai là bộ ba tính năng chuyên sâu về thanh nhạc mà rất ít phần mềm khác có được. "
            "Tính năng thứ tư là Đo nốt cao: hệ thống tách riêng giọng hát bằng mô hình UVR MDX NET, đo cao độ từng mili giây "
            "rồi vẽ trực tiếp lên bàn phím piano ở nửa dưới màn hình, tự ghi chú nốt đỉnh cao nhất và số giây giữ hơi. "
            "Tính năng thứ năm là So sánh hai giọng Compare: bạn đưa hai link hai ca sĩ hát cùng một bài, "
            "hệ thống tự căn khớp hai đường cao độ lên cùng một trục để khán giả so kè trực quan. "
            "Và thứ sáu là Top cao trào Toppeaks: tự lọc ba nốt cao ấn tượng nhất bài rồi ghép thành clip đếm ngược từ Top 3 lên Top 1."
        ),
    ),
    Scene(
        sid="f03_features_viral_podcast",
        chapter_idx=1,
        chapter_title="2. Trọn bộ 8 Tính năng & Thành phẩm",
        title="Tính năng Video dài & Podcast (7-8): Viral Clips 1-N, Split-Screen & Phân tích",
        subtitle_line="Biến podcast dài hàng giờ thành hàng loạt clip ngắn kèm 8 kiểu phụ đề Brand Kit sắc nét",
        visual_kind="showcase_viral",
        bullets=[
            ("7. Viral Clips 1-N", "AI chấm điểm Virality/Hook/Story theo từng chapter hoặc tự fallback Heatmap/RMS."),
            ("Split-Screen 2 diễn giả", "Nhận diện 2 người cùng khung hình để chia đôi màn hình dọc 9:16 trên và dưới."),
            ("8. Phân tích (Analyze)", "Tải nguồn, tách lời, chấm nốt và kiểm tra dữ liệu trước mà không tốn thời gian render."),
            ("Hậu kỳ 4 tỉ lệ & QA", "Xuất 9:16, 4:5, 1:1, 16:9, dịch phụ đề song ngữ, chuẩn âm -16 LUFS & chấm QA."),
        ],
        footer_tip="Từ v0.4.0, cùng một công cụ xử lý trọn vẹn cả kênh Nhạc, Podcast lẫn Talkshow",
        narration=(
            "Nhóm thứ ba mới nhất trên bản v0.4.0 mở rộng sang video dài và podcast. "
            "Tính năng thứ bảy là Cắt nhiều clip viral một thành N: đưa một tập podcast hay talkshow dài hàng giờ vào, "
            "AI sẽ chia cửa sổ thông minh và chấm điểm độ cuốn cho hàng loạt đoạn cắt, tự dự phòng sang YouTube Heatmap khi thiếu key, "
            "kèm chế độ chia đôi khung hình Split-Screen tự động xếp hai diễn giả trên dưới trong khung dọc 9:16. "
            "Tính năng thứ tám là Phân tích Analyze giúp tải và kiểm tra lời, nốt cao trước khi bấm dựng. "
            "Ngoài ra, mọi video đều hỗ trợ xuất bốn tỷ lệ khung hình, dịch phụ đề song ngữ, chuẩn hoá âm lượng âm mười sáu LUFS và tự chấm điểm QA."
        ),
    ),
    Scene(
        sid="f04_features_post_gpu",
        chapter_idx=1,
        chapter_title="2. Trọn bộ 8 Tính năng & Thành phẩm",
        title="Tăng tốc GPU / TPU từ xa (Kaggle · Modal · Colab · Server) cho máy yếu",
        subtitle_line="Chạy tách giọng UVR-MDX & Whisper trên GPU đám mây miễn phí — tự quay về CPU nếu mất mạng",
        visual_kind="ui",
        shot_name="ui_settings_remote_gpu.png",
        callouts=[
            Callout(216, 178, 1168, 48, "1. Bật tăng tốc Remote GPU (tự fallback ONNX CPU)", "#22c55e", label_pos="top", label_x=365),
            Callout(804, 396, 578, 52, "2. Chọn Kaggle (~30h/tuần), Modal ($30/tháng), Colab", "#38bdf8", label_pos="top"),
            Callout(216, 792, 412, 46, "3. Bấm Lưu & Khởi động GPU Kaggle 1-Click", "#ec4899", label_pos="bottom"),
        ],
        bullets=[
            ("Kaggle GPU T4 x2", "Miễn phí ~30 giờ GPU mỗi tuần, nhập Kaggle API Token để khởi động notebook 1-click."),
            ("Modal Serverless GPU", "Gói $30 miễn phí/tháng, tự bật GPU khi có việc và tự ngủ về $0 khi rảnh."),
            ("Google Colab & VPS", "Hỗ trợ dán link Cloudflare Tunnel của Colab hoặc server GPU riêng của bạn."),
            ("An toàn khi rớt mạng", "Nếu GPU từ xa bận hoặc ngắt kết nối, Studio tự động chuyển về ONNX CPU cục bộ."),
        ],
        footer_tip="Nếu máy bạn không có card RTX và dùng bản Lite + Groq Free, không cần bật mục này",
        narration=(
            "Cuối cùng trong hệ sinh thái tính năng là công cụ Tăng tốc GPU từ xa ngay trong Tab Cài đặt. "
            "Nếu máy tính của bạn không có card đồ họa NVIDIA nhưng vẫn muốn chạy các tác vụ nặng như tách giọng chất lượng cao hoặc Whisper cỡ lớn, "
            "bạn có thể kết nối miễn phí tới GPU Tesla T4 hai nhân trên Kaggle với hạn mức khoảng ba mươi giờ mỗi tuần, "
            "hoặc deploy GPU serverless trên Modal hay Google Colab chỉ bằng một cú click. "
            "Đặc biệt khi GPU đám mây hết giờ, Studio tự động chuyển về xử lý cục bộ để công việc không bao giờ bị gián đoạn."
        ),
    ),

    # --- CHƯƠNG 3: Cài đặt Native, Lite/Full & Add-ons (chapter_idx=2) ---
    Scene(
        sid="03_download_release",
        chapter_idx=2,
        chapter_title="3. Cài đặt Native, Lite/Full & Add-ons",
        title="Tải đúng bộ cài Native v0.4.0 (Đã nhúng Python & FFmpeg)",
        subtitle_line="Trang tải chính thức: github.com/nkthienai-lucky/autoclip-vn/releases/tag/v0.4.0",
        visual_kind="releases",
        bullets=[
            ("Windows Wizard (.exe)", "182.3 MB — Trình cài bấm Next hoàn chỉnh, không đòi quyền Admin."),
            ("Windows Portable (.zip)", "260.7 MB — Giải nén là chạy thẳng, tiện mang sang máy khác."),
            ("macOS Apple Silicon (.dmg)", "284.7 MB — Hỗ trợ chip M1 đến M4, kéo app vào Applications."),
            ("Linux (.tar.gz)", "370.7 MB — Đóng gói sẵn Python 3.12 + FFmpeg + thư viện."),
        ],
        footer_tip="Không cần cài Python hay cấu hình biến môi trường PATH phức tạp như trước",
        narration=(
            "Bước đầu tiên, bạn vào trang GitHub Releases phiên bản v0.4.0 của dự án. "
            "Nếu dùng Windows, lựa chọn gọn nhẹ nhất là file AutoClip VN Setup win x64 chấm exe dung lượng 182 chấm 3 megabyte, "
            "hoặc bản giải nén chạy ngay chấm zip 260 chấm 7 megabyte. Người dùng máy Mac chip M tải bản dmg 284 chấm 7 megabyte, "
            "còn Linux dùng file tar chấm gz 370 chấm 7 megabyte. Tất cả bộ cài đều đã đóng gói sẵn Python 3.12 và FFmpeg bên trong."
        ),
    ),
    Scene(
        sid="04_installer_wizard",
        chapter_idx=2,
        chapter_title="3. Cài đặt Native, Lite/Full & Add-ons",
        title="Chạy file .exe & Cách chọn gói Gọn nhẹ (Lite) hay Đầy đủ (Full)",
        subtitle_line="Cài thẳng vào %LOCALAPPDATA%\\AutoClip-VN — mở bằng shortcut Desktop, không nháy cửa sổ đen",
        visual_kind="installer",
        bullets=[
            ("Gọn nhẹ (Lite - Khuyên dùng)", "Chỉ 182 MB lõi Studio + Groq Free STT + YouTube/Telegram/Scheduler."),
            ("Đầy đủ offline (Full)", "Cài luôn tách giọng ONNX CPU (~140 MB) và Whisper cục bộ (~240 MB)."),
            ("Tuỳ chọn (Custom)", "Tích thêm Modal Serverless GPU SDK (~25 MB) nếu dùng GPU đám mây."),
            ("Cửa sổ SmartScreen", "Nếu Windows cảnh báo app mới, bấm More info → Run anyway để chạy."),
        ],
        footer_tip="Phân vân chưa biết chọn gì? Cứ chọn Lite để vào việc trong 10 giây!",
        narration=(
            "Khi chạy file Setup chấm exe trên Windows, nếu Windows Defender hiện màn hình bảo vệ app mới, bạn chỉ cần bấm More info "
            "rồi chọn Run anyway. Ở bước Select Components, trình cài đặt cho bạn ba lựa chọn rất rõ ràng. "
            "Nếu máy bạn có mạng và muốn tối ưu dung lượng, hãy chọn gói Gọn nhẹ Lite để sử dụng Groq Free STT trên mây với chỉ 182 megabyte. "
            "Còn nếu bạn muốn chạy tách giọng nói, đo nốt cao và nhận lời hoàn toàn không cần internet, hãy chọn gói Đầy đủ Full."
        ),
    ),
    Scene(
        sid="05_addons_manager",
        chapter_idx=2,
        chapter_title="3. Cài đặt Native, Lite/Full & Add-ons",
        title="Cài thêm hoặc gỡ Add-ons ngay trong Tab Cài đặt bất cứ lúc nào",
        subtitle_line="Không cần gỡ app cài lại — bấm 1 nút để nâng cấp module AI hoặc GPU NVIDIA CUDA",
        visual_kind="ui",
        shot_name="ui_settings_addons.png",
        callouts=[
            Callout(195, 76, 1210, 405, "Trình quản lý Add-ons: Cài thêm hoặc Gỡ bớt từng gói độc lập ngay trên Web UI", "#38bdf8"),
            Callout(1265, 168, 120, 48, "1-Click cài / gỡ", "#ec4899"),
        ],
        bullets=[
            ("ONNX CPU (~140 MB)", "Mở khóa tách giọng UVR-MDX-NET & đo nốt Swift-F0 ngay trên CPU."),
            ("Whisper Offline (~240 MB)", "Nhận lời faster-whisper cục bộ, hữu ích khi hết hạn mức API ngoài."),
            ("Modal GPU SDK (~25 MB)", "Bật điều khiển GPU T4/L4/A10G serverless với 30 đô miễn phí/tháng."),
            ("NVIDIA CUDA (~1.5 GB)", "Dành riêng cho máy Windows/Linux có card RTX muốn tăng tốc cực nhanh."),
        ],
        footer_tip="Bấm 'Kiểm tra lại' ở góc phải để đồng bộ trạng thái thư viện thực tế trên máy",
        narration=(
            "Điểm rất tiện của kiến trúc Add-ons từ bản 0.3 và hoàn thiện ở 0.4.0 là dù ban đầu bạn chọn gói Lite siêu nhẹ, "
            "sau này vào Tab Cài đặt kéo xuống mục Quản lý gói mở rộng, bạn vẫn có thể bấm Cài thêm từng tính năng bất cứ lúc nào. "
            "Từ tách giọng ONNX CPU 140 megabyte, Whisper chạy offline 240 megabyte, SDK GPU đám mây Modal, "
            "cho đến tăng tốc NVIDIA CUDA đều cài và gỡ gọn bằng một cú click."
        ),
    ),

    # --- CHƯƠNG 4: Doctor 1-Click Diagnostics ---
    Scene(
        sid="06_settings_top_doctor",
        chapter_idx=3,
        chapter_title="4. Kiểm tra hệ thống 1-Click (Doctor)",
        title="Bước kiểm tra đầu tiên sau cài đặt: Chẩn đoán hệ thống Doctor",
        subtitle_line="Xác minh nhanh GPU, CPU, FFmpeg, libass và các cổng tích hợp ngay đầu Tab Cài đặt",
        visual_kind="ui",
        shot_name="ui_settings_top.png",
        callouts=[
            Callout(1110, 152, 290, 48, "1. Bấm nút Kiểm tra hệ thống (Doctor)", "#22c55e"),
            Callout(200, 152, 900, 190, "2. Đèn trạng thái GPU, FFmpeg, ONNX & dung lượng đĩa trống", "#38bdf8"),
        ],
        bullets=[
            ("Xem nhanh phần cứng", "Hiển thị ngay tên card GPU NVIDIA, CPU và thư mục xuất video."),
            ("Thiết bị & Mã hoá", "Khuyên để Tự động (Auto) để tự tận dụng NVENC hoặc chuyển về libx264."),
            ("Đo nốt cao chuẩn xác", "Mục Chế độ quét nên chọn Chính xác (tách giọng sạch cả bài)."),
        ],
        footer_tip="Mẹo: Cũng có thể chạy trên terminal bằng lệnh autoclip-vn doctor --json",
        narration=(
            "Ngay sau khi cài xong, bạn mở Tab Cài đặt. Ở phần trên cùng là bảng trạng thái phần cứng, thiết bị mã hoá và luồng CPU. "
            "Thay vì phải tự dò lỗi bằng tay nếu thiếu thư viện, phiên bản v0.4.0 bổ sung nút Kiểm tra hệ thống Doctor ngay góc phải. "
            "Bạn chỉ cần bấm vào nút này để hệ thống tự rà soát toàn bộ môi trường trước khi bắt đầu dựng video đầu tiên."
        ),
    ),
    Scene(
        sid="07_doctor_modal",
        chapter_idx=3,
        chapter_title="4. Kiểm tra hệ thống 1-Click (Doctor)",
        title="Modal Doctor: Kiểm tra 10 hạng mục từ libass, yt-dlp đến ổ đĩa",
        subtitle_line="Báo xanh Đạt / Cảnh báo / Lỗi kèm gợi ý sửa lỗi tiếng Việt và nút Sao chép báo cáo 1-click",
        visual_kind="ui",
        shot_name="ui_doctor_modal.png",
        callouts=[
            Callout(465, 62, 670, 775, "Bảng chẩn đoán 6 nhóm: Python, FFmpeg/libass, yt-dlp, ONNX, Tích hợp & Ổ đĩa", "#22c55e"),
            Callout(638, 670, 190, 48, "Sao chép báo cáo nhanh khi cần hỗ trợ", "#38bdf8"),
        ],
        bullets=[
            ("libass & FFmpeg", "Xác nhận FFmpeg có đủ bộ lọc burn-in phụ đề ASS/karaoke chuẩn xác."),
            ("NVENC & yt-dlp", "Kiểm tra khả năng xuất video bằng GPU và phiên bản tải nguồn mới nhất."),
            ("ONNX & API Key", "Kiểm tra đã nạp đủ model tách giọng, đo nốt, nhận diện mặt và LLM/STT."),
            ("1-Click Copy Report", "Xuất báo cáo gọn sạch (đã che toàn bộ API key) để gửi hỗ trợ ngay."),
        ],
        footer_tip="Khi cả 10 mục hiện nhãn Đạt màu xanh là hệ thống đã sẵn sàng 100%",
        narration=(
            "Bảng chẩn đoán Doctor sẽ kiểm tra sáu nhóm quan trọng gồm Python và đường dẫn dữ liệu, FFmpeg cùng bộ lọc phụ đề libass, "
            "khả năng tăng tốc h264 NVENC, yt-dlp tải nguồn, các model AI và dung lượng trống ổ đĩa. "
            "Nếu có mục nào còn thiếu như quên nhập key hay chưa bật add-on, Doctor sẽ hiện hướng dẫn khắc phục bằng tiếng Việt. "
            "Ngoài ra bạn có nút Sao chép báo cáo ở phía dưới để copy nhanh thông số hệ thống mà không lo lộ API key."
        ),
    ),

    # --- CHƯƠNG 5: Lấy Key Free, Chọn Model & Thống kê AI ---
    Scene(
        sid="08_get_free_api_keys",
        chapter_idx=4,
        chapter_title="5. Lấy Key Free, Model AI & Chi phí",
        title="Lấy miễn phí API Key chính hãng Google AI Studio & Groq Console",
        subtitle_line="Không cần thẻ Visa/Mastercard — mất chưa tới 2 phút với tài khoản Gmail có sẵn",
        visual_kind="api_keys",
        bullets=[
            ("Groq Free (gsk_...)", "Miễn phí ~2 giờ nhận lời tiếng Việt mỗi ngày với whisper-large-v3-turbo."),
            ("Google Gemini (AIza...)", "Gói Free Tier mạnh mẽ cho gemini-2.5-flash để gợi ý caption & chọn clip."),
            ("Chọn Model chính hãng", "Không cần nhớ mã model — mọi tên model chuẩn nằm sẵn trong dropdown."),
            ("Bảo mật lưu cục bộ", "Key được che dấu và tự động lọc khỏi log, webhook cũng như MCP output."),
        ],
        footer_tip="Combo khuyên dùng 0 đồng: LLM chọn Google Gemini + STT chọn Groq Free",
        narration=(
            "Để chạy AI miễn phí mà chất lượng cao, bạn cần hai API key đều không đòi thẻ tín dụng. "
            "Thứ nhất là vào console chấm groq chấm com gạch chéo keys, đăng nhập bằng Gmail, bấm Create API Key để nhận khóa bắt đầu "
            "bằng gsk gạch dưới. Khóa này giúp chạy model whisper large v3 turbo nhận diện giọng nói tiếng Việt miễn phí khoảng hai giờ audio mỗi ngày. "
            "Thứ hai là vào aistudio chấm google chấm com gạch chéo apikey để lấy khóa AIza chạy gemini 2.5 flash chấm điểm clip viral, viết tiêu đề và dịch lời."
        ),
    ),
    Scene(
        sid="09_select_official_models",
        chapter_idx=4,
        chapter_title="5. Lấy Key Free, Model AI & Chi phí",
        title="Nhập Key & Chọn Model từ Dropdown chính hãng trong Tab Cài đặt",
        subtitle_line="Hỗ trợ preset sẵn cho Google Gemini, Groq, OpenAI và Custom API (Ollama/OpenRouter)",
        visual_kind="ui",
        shot_name="ui_settings_api_models.png",
        callouts=[
            Callout(810, 68, 595, 315, "1. LLM: Chọn Google Gemini -> gemini-2.5-flash -> dán AIza & Lưu", "#22c55e"),
            Callout(195, 415, 595, 430, "2. STT: Chọn Groq Free -> whisper-large-v3-turbo -> dán gsk_ & Test", "#ec4899"),
        ],
        bullets=[
            ("Chọn chuẩn theo hãng", "Đổi nhà cung cấp là danh sách model hợp lệ tự động cập nhật tương ứng."),
            ("Dùng Custom API?", "Chuyển sang 'Custom API' nếu muốn trỏ tới Ollama cục bộ hoặc OpenRouter."),
            ("Test kết nối tại chỗ", "Bấm 'Lưu & thử kết nối' để xác nhận key sống và đúng model trước khi chạy."),
        ],
        footer_tip="Nếu muốn chạy offline hoàn toàn, đổi Nguồn nhận lời STT sang Whisper cục bộ",
        narration=(
            "Quay lại Tab Cài đặt, ở cột bên phải phần Trí tuệ nhân tạo LLM, bạn chọn Nhà cung cấp là Google Gemini, "
            "tiếp theo ở ô Chọn model giữ đúng gemini 2.5 flash rồi dán key AIza vào ô API Key và bấm Lưu và thử kết nối. "
            "Ngay bên dưới ở khung Nhận diện lời bài hát STT, bạn chọn Nguồn nhận lời là Dùng API ngoài hoặc bấm nút cài nhanh Groq Free, "
            "chọn model whisper large v3 turbo, dán khóa gsk gạch dưới và bấm Lưu và thử kết nối để kiểm tra ngay tại chỗ."
        ),
    ),
    Scene(
        sid="10_ai_usage_dashboard",
        chapter_idx=4,
        chapter_title="5. Lấy Key Free, Model AI & Chi phí",
        title="Theo dõi lượng Token, phút STT & Chi phí AI (7 ngày / 30 ngày)",
        subtitle_line="Minh bạch từng lượt gọi LLM/STT — nhận diện rõ Free Tier = $0 ngay trong Studio",
        visual_kind="ui",
        shot_name="ui_settings_ai_usage.png",
        callouts=[
            Callout(200, 68, 1210, 385, "Thống kê AI: Tổng lượt gọi, Token vào/ra, Phút audio STT & Chi phí ước tính", "#38bdf8"),
            Callout(960, 74, 155, 42, "Chuyển nhanh 7 ngày / 30 ngày", "#ec4899"),
            Callout(1250, 322, 125, 36, "Groq Free STT = $0", "#22c55e"),
        ],
        bullets=[
            ("Lọc 7 ngày / 30 ngày", "Kiểm soát nhanh mức tiêu thụ AI theo tuần hoặc theo tháng."),
            ("Tách theo công đoạn", "Biết rõ bao nhiêu lượt cho stt, viral_select, subtrans hay copy."),
            ("Cảnh báo chi phí", "Nếu chuyển sang model trả phí, thẻ sẽ hiển thị chi phí ước tính theo giá tham chiếu."),
        ],
        footer_tip="Dữ liệu lưu gọn trong SQLite studio.db và hỗ trợ truy vấn qua /api/usage/ai",
        narration=(
            "Kéo xuống bên dưới trong Tab Cài đặt, phiên bản v0.4.0 thêm bảng Thống kê AI và Chi phí. "
            "Bạn có thể chuyển đổi nhanh giữa chế độ bảy ngày và ba mươi ngày để xem tổng số lượt gọi, tổng token đầu vào đầu ra, "
            "số phút âm thanh đã nhận diện giọng nói và chi phí ước tính. Các lượt dùng qua Groq Free sẽ được đánh dấu nhãn xanh Free Tier 0 đô "
            "và tách chi tiết từng công đoạn để bạn tối ưu hạn mức miễn phí mỗi ngày."
        ),
    ),

    # --- CHƯƠNG 6: Brand Kit & 8 Kiểu phụ đề Viral ---
    Scene(
        sid="11_brand_kit_presets",
        chapter_idx=5,
        chapter_title="6. Brand Kit & 8 Kiểu phụ đề Viral",
        title="Brand Kit & 8 Kiểu chữ Caption Viral kèm Xem trước trực tiếp 9:16",
        subtitle_line="Tạo bộ nhận diện kênh một lần — tự áp màu, font, cỡ chữ và vị trí Y cho mọi clip mới",
        visual_kind="ui",
        shot_name="ui_settings_brandkit.png",
        callouts=[
            Callout(215, 148, 865, 126, "1. Chọn Brand Kit & 1 trong 8 Preset Viral", "#22c55e", label_pos="top"),
            Callout(215, 282, 865, 300, "2. Chỉnh Màu, Phông chữ Be Vietnam Pro & bấm Lưu", "#ec4899", label_pos="bottom"),
            Callout(1110, 142, 290, 480, "3. Xem trước 9:16 trực tiếp", "#38bdf8", label_pos="bottom"),
        ],
        bullets=[
            ("8 Preset chuyên nghiệp", "Hormozi, Box Highlight, Podcast Clean, MrBeast Pop, Minimal Cinema, Karaoke Neon, Modern, Classic."),
            ("3 màu chuẩn xác", "Chỉnh màu chữ chính, màu từ đang đọc (Accent) và màu viền hoặc hộp nền."),
            ("Đo font Be Vietnam Pro", "Hỗ trợ dấu tiếng Việt sắc nét tuyệt đối, chỉnh tỉ lệ cỡ chữ và vị trí dọc Y%."),
        ],
        footer_tip="Bấm 'Kích hoạt' để tự áp cho cả job nhạc lẫn podcast mà không cần chọn lại mỗi lần",
        narration=(
            "Tính năng Brand Kit giúp kênh của bạn giữ màu sắc và kiểu phụ đề đồng nhất mà không phải chỉnh tay lại từng video. "
            "Trong mục Brand Kit ở Tab Cài đặt, bạn có sẵn các mẫu gợi ý như Hormozi hồng vàng, Podcast sạch sẽ hoặc tự tạo bộ kit riêng. "
            "Tại ô Preset Caption có tới tám phong cách chữ thời thượng như Hormozi nhấn 1 đến 3 từ lớn, MrBeast Pop phóng to từ đang nói, "
            "Box Highlight đóng hộp chữ hay Podcast Clean. Khung xem trước 9:16 bên phải phản ánh ngay lập tức khi bạn đổi màu hay vị trí dọc."
        ),
    ),

    # --- CHƯƠNG 7: Quy trình dựng 4 Tab + Viral 1-N & Split-Screen ---
    Scene(
        sid="12_step1_discover",
        chapter_idx=6,
        chapter_title="7. Quy trình dựng: Viral 1-N & Split-Screen",
        title="Bước 1 — Tab Tìm nguồn: Săn bài hát, Podcast hoặc Video tổng hợp",
        subtitle_line="Chọn loại nội dung Âm nhạc / Podcast / Tổng hợp — AI mở rộng từ khoá và chấm điểm chất lượng",
        visual_kind="ui",
        shot_name="ui_discover.png",
        callouts=[
            Callout(215, 215, 1170, 105, "1. Chọn loại nội dung (Âm nhạc <=15p hoặc Podcast/Talkshow) & nhập chủ đề", "#38bdf8"),
            Callout(215, 512, 1170, 58, "2. Chọn kiểu dựng mặc định rồi bấm 'Duyệt & tạo video' hoặc 'Gửi sang Tạo mới'", "#ec4899"),
            Callout(1100, 620, 250, 170, "3. Bảng điểm 0–100 + thẻ CC có phụ đề", "#22c55e", label_pos="bottom"),
        ],
        bullets=[
            ("Đa chế độ quét", "Lọc theo độ dài, lượt xem, ngôn ngữ và điều kiện có phụ đề CC hoặc bỏ qua."),
            ("Chấm điểm đa tiêu chí", "Cộng điểm theo lượt xem, độ dài chuẩn, phụ đề và khớp từ khoá chủ đề."),
            ("Chờ duyệt thông minh", "Tick chọn nhiều video cùng lúc rồi đẩy thẳng vào Hàng đợi dựng hàng loạt."),
        ],
        footer_tip="Nếu muốn tự tay cấu hình Split-Screen hay Brand Kit trước khi chạy, bấm 'Gửi sang Tạo mới'",
        narration=(
            "Bắt đầu quy trình dựng thực chiến tại Tab Tìm nguồn. Ở đây có hai chế độ là Tìm theo chủ đề và Nhập link danh sách YouTube. "
            "Bạn chọn Loại nội dung phù hợp như Âm nhạc dưới 15 phút hoặc Podcast phỏng vấn dài, gõ chủ đề cần săn rồi bấm Tìm video phù hợp. "
            "Hệ thống sẽ chấm điểm từng ứng viên trên thang 100 kèm nhãn phụ đề CC. Bạn chỉ cần tick chọn các video ưng ý, "
            "chọn kiểu dựng và bấm Duyệt để xếp thẳng vào hàng đợi hoặc bấm Gửi sang Tạo mới để tinh chỉnh sâu hơn."
        ),
    ),
    Scene(
        sid="13_step2_create_viral_split",
        chapter_idx=6,
        chapter_title="7. Quy trình dựng: Viral 1-N & Split-Screen",
        title="Bước 2 — Tab Tạo mới: Viral Clips 1-N, Split-Screen & Tải file .SRT/.VTT",
        subtitle_line="Cắt 1 video dài ra nhiều clip viral, tự chia đôi màn hình 2 diễn giả & nạp sẵn phụ đề",
        visual_kind="ui",
        shot_name="ui_create_viral.png",
        callouts=[
            Callout(202, 682, 290, 64, "1. Kiểu Cắt nhiều clip viral (1-N)", "#ec4899", label_pos="top"),
            Callout(512, 422, 860, 48, "2. Tải sẵn file .srt / .vtt để bỏ qua bước STT AI", "#38bdf8", label_pos="top"),
            Callout(512, 658, 425, 148, "3. Bật 'Duyệt trước khi render' + Tuỳ chỉnh Split-Screen & Brand Kit", "#22c55e", label_pos="bottom"),
        ],
        bullets=[
            ("Cơ chế Viral 1-N", "AI quét toàn bộ video hoặc các chapter YouTube, chấm điểm Virality/Hook/Story."),
            ("Dự phòng 0 đồng", "Nếu không dùng LLM hoặc gặp lỗi mạng, tự fallback sang YouTube Heatmap/RMS."),
            ("Split-Screen 2 người", "Trong Tuỳ chỉnh nội dung, chọn bố cục Split-Screen để xếp 2 mặt trên/dưới."),
            ("Hỗ trợ sẵn .SRT / .VTT", "Thả file phụ đề có sẵn giúp dựng video nhanh gấp đôi và tiết kiệm quota STT."),
        ],
        footer_tip="Gợi ý: Bật 'Duyệt trước khi render' để chỉ render những đoạn thực sự cuốn nhất",
        narration=(
            "Tại Tab Tạo mới, ngoài bảy kiểu dựng nhạc quen thuộc, v0.4.0 có thêm chế độ Cắt nhiều clip viral một thành N. "
            "Bạn dán link video dài hoặc kéo thả file từ máy vào. Nếu đã chuẩn bị sẵn file phụ đề chấm srt hoặc vtt, thả thẳng vào ô Tải sẵn phụ đề "
            "để bỏ qua bước nhận diện giọng nói. Phía dưới bạn chỉnh số clip tối đa, độ dài từ 20 đến 60 giây, "
            "bật Tuỳ chọn Duyệt trước khi render và mở mục Tuỳ chỉnh nội dung để chọn bố cục chia đôi Split-Screen cùng Brand Kit rồi bấm Bắt đầu tạo video."
        ),
    ),
    Scene(
        sid="14_step3_queue_overview",
        chapter_idx=6,
        chapter_title="7. Quy trình dựng: Viral 1-N & Split-Screen",
        title="Bước 3 — Tab Hàng đợi: Theo dõi tiến độ GPU/CPU & Badge chờ duyệt",
        subtitle_line="Màu trạng thái rõ ràng, xem nhật ký xử lý theo thời gian thực và lọc nhanh Đang chạy / Xong / Lỗi",
        visual_kind="ui",
        shot_name="ui_queue.png",
        callouts=[
            Callout(940, 108, 288, 44, "1. Lọc: Tất cả / Đang chạy / Xong / Lỗi", "#38bdf8", label_pos="bottom"),
            Callout(590, 476, 142, 34, "2. Nhãn chờ duyệt N clip", "#f59e0b", label_pos="bottom"),
            Callout(1022, 444, 206, 48, "3. Bấm mở Modal duyệt clip", "#ec4899", label_pos="top"),
        ],
        bullets=[
            ("Tài nguyên trực tiếp", "Thanh trên cùng hiển thị trạng thái CPU, VRAM GPU và tiến trình worker nền."),
            ("Nhật ký không giật trang", "Nút Nhật ký mở log chi tiết ngay bên dưới mà không làm mất vị trí cuộn."),
            ("Phân biệt rõ Job 1-N", "Job phân tích xong sẽ dừng ở nhãn 'Chờ duyệt N clip' để tiết kiệm thời gian render."),
        ],
        footer_tip="Job thường hoàn tất hiện nút hồng 'Mở video' nhảy thẳng sang Trình chỉnh sửa",
        narration=(
            "Sang Tab Hàng đợi xử lý, mọi công việc đang chờ, đang chạy hay đã hoàn tất đều được cập nhật trực tiếp. "
            "Với các job Cắt nhiều clip viral bật chế độ duyệt trước, khi AI chấm điểm xong sẽ hiện nhãn màu vàng báo Chờ duyệt 4 clip "
            "kèm nút màu hồng Xem và chọn clip ứng viên. Bạn chỉ cần bấm nút này để chọn các đoạn hay nhất đưa vào render thực sự."
        ),
    ),
    Scene(
        sid="15_step3b_candidates_modal",
        chapter_idx=6,
        chapter_title="7. Quy trình dựng: Viral 1-N & Split-Screen",
        title="Duyệt Ứng Viên Viral Clips: Xem điểm Virality, Lý do AI & Render chọn lọc",
        subtitle_line="Hiển thị rõ mốc thời gian, thời lượng, nguồn chấm điểm (LLM hay Heatmap) và trạng thái từng clip con",
        visual_kind="ui",
        shot_name="ui_candidates_modal.png",
        callouts=[
            Callout(495, 134, 195, 34, "1. Nguồn chấm điểm (LLM / Heatmap)", "#22c55e", label_pos="top"),
            Callout(872, 166, 238, 42, "3. Render các clip đã chọn", "#ec4899", label_pos="top"),
            Callout(495, 578, 615, 108, "2. Điểm Viral, Thời lượng & Lý do AI gợi ý", "#38bdf8", label_pos="bottom"),
        ],
        bullets=[
            ("Sắp xếp theo điểm số", "Các đoạn mở đầu hook mạnh, cao trào được xếp ở đầu danh sách."),
            ("Chọn tất cả hoặc lẻ", "Checkbox đồng bộ thông minh, bấm render tự tạo từng job con độc lập."),
            ("Theo dõi job con trực tiếp", "Đã render sẽ hiện trạng thái thực (Đang chờ / Hoàn tất / Lỗi) kèm nút mở nhanh."),
        ],
        footer_tip="Giúp bạn tránh render thừa các đoạn nhạt và giữ nguyên chất lượng phụ đề/Brand Kit",
        narration=(
            "Trong cửa sổ duyệt ứng viên, AutoClip VN hiển thị rõ nguồn chấm điểm là LLM hay dự phòng Heatmap, danh sách từng đoạn cắt "
            "kèm mốc phút giây bắt đầu kết thúc, tổng thời lượng và lời giải thích vì sao đoạn đó có tiềm năng viral. "
            "Bạn tick chọn một hoặc nhiều ứng viên ưng ý rồi bấm Render các clip đã chọn. Hệ thống sẽ tự tạo các job con chạy song song "
            "với đúng Brand Kit và kiểu bố cục bạn đã cài đặt ban đầu."
        ),
    ),
    Scene(
        sid="16_step4_library_and_editor",
        chapter_idx=6,
        chapter_title="7. Quy trình dựng: Viral 1-N & Split-Screen",
        title="Bước 4 — Thư viện & Timeline Editor: Chỉnh lời, cắt đoạn & đổi Preset đa tỉ lệ",
        subtitle_line="Sửa chính tả từng câu phụ đề, đổi Preset/Brand Kit trực tiếp và xuất thêm 4:5 · 1:1 · 16:9",
        visual_kind="ui",
        shot_name="ui_editor.png",
        callouts=[
            Callout(32, 34, 415, 472, "1. Khung Xem trước 9:16 + chuyển đổi nhanh 4:5, 1:1, 16:9", "#38bdf8", label_pos="bottom"),
            Callout(798, 378, 718, 72, "2. Đổi trực tiếp Kiểu chữ Caption & Brand Kit trong Editor", "#ec4899", label_pos="top"),
            Callout(15, 815, 790, 82, "3. Track cắt đoạn (S: tách đoạn, Ctrl+Z hoàn tác, Xuất video thật)", "#22c55e", label_pos="top"),
        ],
        bullets=[
            ("Đổi Preset không cần chạy lại AI", "Chỉ tốn vài giây render lại khi đổi từ Hormozi sang Box Highlight hay Karaoke Neon."),
            ("Sửa lời & Hook Card", "Click trực tiếp để sửa chính tả câu hát, thay câu Hook vàng phía trên."),
            ("Xuất đa nền tảng 1-click", "Bấm Xuất 4:5 cho Facebook, 1:1 cho Instagram hay 16:9 ngang ngay từ cùng một bản nháp."),
        ],
        footer_tip="Mọi bản nháp tự lưu lịch sử Undo/Redo giúp bạn thử nghiệm thoải mái không lo hỏng",
        narration=(
            "Sau khi render xong, mở Tab Thư viện và bấm vào dự án để vào trình Timeline Editor. "
            "Bên trái là khung xem trước hỗ trợ bốn tỷ lệ khung hình 9:16, 4:5, 1:1 và 16:9. Phía dưới là thanh timeline cắt ghép trực quan "
            "cho phép kéo mép chọn điểm vào ra hoặc bấm phím S để tách đoạn. Đặc biệt ở bản v0.4.0, cột thuộc tính bên phải có thêm ô chọn "
            "Kiểu chữ Caption và Brand Kit để bạn đổi giao diện chữ ngay trong Editor rồi bấm Xuất video thật."
        ),
    ),

    # --- CHƯƠNG 8: OAuth Google, Telegram & Đăng bài YouTube ---
    Scene(
        sid="17_oauth_google_1click",
        chapter_idx=7,
        chapter_title="8. OAuth Google, Telegram & Đăng YouTube",
        title="Kết nối Google OAuth 1-Click & Bot Telegram điều khiển 2 chiều",
        subtitle_line="An toàn với chuẩn PKCE — Tự cấp quyền YouTube Shorts, Google Sheets và ghép đôi Telegram",
        visual_kind="oauth",
        bullets=[
            ("OAuth Google 1-Click", "Không cần tải JSON Google Cloud rườm rà trừ khi muốn xài app riêng."),
            ("Tự động làm mới Token", "Lưu refresh_token cục bộ để lịch đăng chạy suốt nhiều tháng không ngắt quãng."),
            ("Google Sheets Event Log", "Bấm 1 nút 'Tạo Sheet tự động' để đồng bộ toàn bộ job & kết quả đăng."),
            ("Telegram Bot 2 chiều", "Gửi lệnh /clip, /viral, /notcao, /discover, /publish ngay trên điện thoại."),
        ],
        footer_tip="Token và dữ liệu cá nhân lưu hoàn toàn trên ổ cứng cá nhân, không gửi qua server thứ ba",
        narration=(
            "Chuyển sang phần tự động hóa xuất bản. Thay vì phải tự tạo project phức tạp trên Google Cloud Console, "
            "bạn chỉ cần vào Tab Cài đặt bấm nút Kết nối Google một chạm. Trình duyệt mở trang đăng nhập Gmail an toàn theo chuẩn OAuth PKCE, "
            "bạn xác nhận quyền cho kênh YouTube Shorts và Google Sheets là Studio tự lưu token về máy để tự động gia hạn. "
            "Tương tự, với Telegram Bot, bạn tạo bot qua BotFather lấy token, dán vào Studio và quét link ghép đôi để ra lệnh làm video từ xa qua điện thoại."
        ),
    ),
    Scene(
        sid="18_settings_integrations_ui",
        chapter_idx=7,
        chapter_title="8. OAuth Google, Telegram & Đăng YouTube",
        title="Bật Tự động hoá & Lịch săn video hằng ngày trong Tab Cài đặt",
        subtitle_line="Tự đăng bài đến giờ hẹn, ghi nhật ký Google Sheets và quét nguồn tự động theo giờ cố định",
        visual_kind="ui",
        shot_name="ui_settings_integrations.png",
        callouts=[
            Callout(200, 180, 1210, 175, "1. Google: Đã kết nối tài khoản kênh + nút Tạo Sheet tự động", "#22c55e"),
            Callout(200, 425, 1210, 290, "2. Telegram Bot: Link ghép đôi 1-Click + chọn sự kiện báo tin", "#38bdf8"),
        ],
        bullets=[
            ("Chọn sự kiện thông báo", "Tick riêng job.done, job.failed, post.published để điện thoại không bị spam."),
            ("Lịch săn nguồn hằng ngày", "Cài giờ cố định mỗi sáng tự quét video mới theo chủ đề bạn đặt sẵn."),
            ("Auto-Publish theo phút", "Cứ vài phút worker nền sẽ tự kiểm tra các bài đã duyệt tới giờ đăng."),
        ],
        footer_tip="Có nút 'Gửi test' cho cả Google Sheets lẫn Telegram để kiểm tra thông suốt tức thì",
        narration=(
            "Đây là giao diện thực tế trong mục Kết nối nhanh và Tự động hoá. Ở phần một, sau khi kết nối Google bạn thấy ngay email kênh hiển thị "
            "và nút Tạo Sheet tự động màu hồng. Ở phần hai là cấu hình Telegram Bot hai chiều cùng các hộp tick chọn thông báo khi xong video, "
            "khi lỗi hoặc khi đăng bài thành công. Kéo nhẹ xuống dưới là bảng Lịch tự động Scheduler giúp kênh chạy đều đặn hằng ngày ngay cả khi bạn không ngồi máy."
        ),
    ),
    Scene(
        sid="19_publish_youtube_zip",
        chapter_idx=7,
        chapter_title="8. OAuth Google, Telegram & Đăng YouTube",
        title="Tab Đăng & Lịch: Chọn Danh mục YouTube, Chế độ hiển thị & Xuất ZIP TikTok",
        subtitle_line="Hẹn giờ chuẩn xác với category_id & privacy_status (Công khai / Không công khai / Riêng tư)",
        visual_kind="ui",
        shot_name="ui_publish_table.png",
        callouts=[
            Callout(195, 22, 600, 390, "1. Soạn bài nháp, hẹn giờ nhanh (+1h / 19:00 / Ngày mai 12h) & lưu kết nối", "#38bdf8", label_pos="top"),
            Callout(545, 595, 130, 220, "2. Pill màu rõ Private / Public & tên Danh mục YouTube", "#22c55e", label_pos="top"),
            Callout(1172, 784, 225, 48, "3. Xuất gói ZIP TikTok / Reels hoặc Đăng ngay", "#ec4899", label_pos="top"),
        ],
        bullets=[
            ("Quản lý quyền riêng tư", "Hiển thị nhãn màu xanh cho Công khai, xám cho Riêng tư để tránh đăng nhầm."),
            ("Đúng danh mục YouTube", "Hỗ trợ Âm nhạc (10), Con người & Blog (22), Giải trí (24), Giáo dục (27)..."),
            ("Gói ZIP đầy đủ", "Tải về video.mp4 kèm caption.txt, hashtags.txt và hướng dẫn đăng lên TikTok/Reels."),
        ],
        footer_tip="Bắt buộc tick ô xác nhận bản quyền trước khi bấm Duyệt hoặc Đăng để đảm bảo an toàn kênh",
        narration=(
            "Ở Tab Đăng và Lịch, bạn chọn video thành phẩm, điền tiêu đề, mô tả, hashtag và chọn danh mục YouTube như Âm nhạc hay Giải trí "
            "cùng trạng thái Công khai, Không công khai hoặc Riêng tư. Phiên bản mới hiển thị nhãn màu rất rõ ở cột Nền tảng giúp bạn kiểm tra kỹ trước khi xuất bản. "
            "Đối với TikTok hoặc Facebook Reels, nút ZIP đóng gói gọn video kèm file chữ caption để bạn đăng chéo nhanh chóng."
        ),
    ),

    # --- CHƯƠNG 9: Tự động hóa nâng cao: MCP Server & Webhooks ---
    Scene(
        sid="20_mcp_server_ai_agent",
        chapter_idx=8,
        chapter_title="9. Tự động hóa MCP Server & Webhooks",
        title="MCP Server v0.4.0: Điều khiển toàn bộ Studio bằng AI Agent qua ngôn ngữ tự nhiên",
        subtitle_line="Chạy lệnh `autoclip-vn mcp` để kết nối Claude Desktop, Cursor hoặc Antigravity với 10 công cụ",
        visual_kind="mcp",
        bullets=[
            ("10 MCP Tools chuẩn JSON-RPC", "list_concepts, discover_videos, create_job, list_clip_candidates, render_clip_candidates..."),
            ("3 Resources đọc trực tiếp", "autoclip://concepts, autoclip://brand-kits và autoclip://usage/ai."),
            ("An toàn bảo mật 2 lớp", "Không rò rỉ API key ra stdout và giới hạn kích thước bản tin phòng tràn RAM."),
            ("Kịch bản Prompt thực tế", "'Hãy tìm 3 podcast khởi nghiệp, cắt viral 1→N kèm Hormozi và báo tổng chi phí AI!'"),
        ],
        footer_tip="Cấu hình 4 dòng JSON trong claude_desktop_config.json hoặc mcp.json là chạy ngay",
        narration=(
            "Một điểm nâng cấp rất giá trị trên v0.4.0 cho người dùng nâng cao và lập trình viên là tích hợp sẵn MCP Server. "
            "Chỉ cần khai báo lệnh autoclip vn cách mcp trong Claude Desktop, Cursor hay Antigravity, trợ lý AI của bạn sẽ có ngay mười công cụ "
            "để tự tìm video trên YouTube, chạy job cắt nhiều clip viral, xem bảng điểm ứng viên, ra lệnh render chọn lọc và kiểm tra ngân sách token AI "
            "chỉ bằng câu lệnh tiếng Việt tự nhiên mà không cần tự bấm giao diện."
        ),
    ),
    Scene(
        sid="21_webhooks_n8n_make",
        chapter_idx=8,
        chapter_title="9. Tự động hóa MCP Server & Webhooks",
        title="Webhooks HMAC-SHA256: Nối dây chuyền công nghiệp với n8n, Make.com & Zapier",
        subtitle_line="Bắn sự kiện thời gian thực khi xong job và mở cổng nhận lệnh kích hoạt từ hệ thống ngoài",
        visual_kind="ui",
        shot_name="ui_settings_webhooks.png",
        callouts=[
            Callout(200, 42, 1210, 415, "1. Đăng ký Endpoint Webhook + Test Ping + Xem lịch sử gửi thành công/thất bại", "#38bdf8"),
            Callout(200, 480, 1210, 185, "2. Mở rộng quy trình nhiều kênh qua n8n / Make.com bằng chữ ký HMAC-SHA256", "#ec4899"),
        ],
        bullets=[
            ("Chữ ký HMAC-SHA256", "Chống giả mạo gói tin kèm chống SSRF bảo vệ mạng nội bộ."),
            ("Tự thử lại thông minh", "Khi endpoint ngoài bận, hệ thống tự retry theo cấp số nhân không mất sự kiện."),
            ("Gom trọn quy trình đa kênh", "Tự động đẩy bài mới sang Notion, Discord, Slack hoặc server lưu trữ nội bộ."),
        ],
        footer_tip="Nếu chỉ vận hành 1-2 kênh cá nhân, OAuth + Telegram + Scheduler tích hợp sẵn đã quá đủ",
        narration=(
            "Cuối Tab Cài đặt là khu vực Webhooks nâng cao dành cho những ai vận hành chuỗi nhiều kênh bằng n8n, Make chấm com hoặc backend riêng. "
            "Bạn thêm đường dẫn Webhook, chọn các sự kiện như hoàn tất job hay đăng bài thành công, kèm khóa bí mật ký HMAC SHA256. "
            "Hệ thống có sẵn nút Gửi thử ping và bảng theo dõi trạng thái từng lần bắn để bạn kiểm tra luồng kết nối tức thì."
        ),
    ),

    # --- CHƯƠNG 10: Tổng kết Combo 0 đồng v0.4.0 ---
    Scene(
        sid="22_summary_combo_0d",
        chapter_idx=9,
        chapter_title="10. Tổng kết Combo 0 đồng v0.4.0",
        title="Tổng kết Lộ trình 4 Bước chạy AutoClip-VN v0.4.0 Chuẩn 0 Đồng",
        subtitle_line="Gọn nhẹ lúc cài · Miễn phí lúc chạy AI · Đồng bộ Brand Kit · Tự động xuất bản",
        visual_kind="summary",
        bullets=[
            ("1. Cài v0.4.0 Lite", "Tải file .exe (182.3 MB) / .dmg / .tar.gz → chạy Doctor kiểm tra 10/10 Xanh."),
            ("2. Nhập Key AI 0 đồng", "Groq Free (gsk_...) + Google Gemini (AIza...) từ dropdown chính hãng."),
            ("3. Kích hoạt Brand Kit", "Chọn 1 trong 8 Preset chữ Viral, cài đặt OAuth YouTube & Telegram 1-Click."),
            ("4. Săn · Cắt 1-N · Đăng", "Dùng Tìm nguồn / Viral Clips 1→N / Split-Screen / MCP Server tự động hoá."),
        ],
        footer_tip="Cảm ơn bạn đã theo dõi! Chúc kênh Shorts & Reels của bạn bùng nổ lượt xem!",
        narration=(
            "Vậy là chúng ta đã đi qua toàn bộ quy trình sử dụng AutoClip VN phiên bản 0 chấm 4 chấm 0. "
            "Hãy nhớ đúng bốn bước chuẩn không đồng: Một, tải bản Lite tại GitHub Releases v0.4.0 và bấm kiểm tra Doctor cho cả mười mục đạt màu xanh. "
            "Hai, lấy khóa miễn phí Groq Free cùng Google Gemini và chọn model ngay trong dropdown. Ba, kích hoạt một Brand Kit từ tám mẫu chữ viral "
            "và kết nối Google OAuth một chạm kèm Telegram Bot. Bốn, săn video ở Tab Tìm nguồn, tận dụng Viral Clips một thành N cùng Split-Screen "
            "và hẹn giờ xuất bản tự động. Chúc bạn xây dựng kênh Shorts và Reels thật hiệu quả!"
        ),
    ),
]


def _fmt_srt_time(sec: float) -> str:
    ms_total = max(0, round(sec * 1000))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def _fmt_chapter_time(sec: float) -> str:
    s = max(0, int(round(sec)))
    mm, ss = divmod(s, 60)
    return f"{mm:02d}:{ss:02d}"


def _parse_srt_time(tok: str) -> float:
    tok = tok.strip().replace(".", ",")
    hh, mm, rest = tok.split(":")
    ss, ms = rest.split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def _wrap_vi_subtitle(text: str, width: int = 48) -> str:
    clean = " ".join(text.split())
    if len(clean) <= width:
        return clean
    mid = len(clean) // 2
    best = clean.rfind(" ", 0, mid + 8)
    if best <= 6:
        best = clean.find(" ", mid)
    if best > 0:
        return clean[:best].strip() + "\n" + clean[best + 1 :].strip()
    return clean


def _split_cue_chunks(st: float, en: float, text: str, max_chars: int = 84) -> list[tuple[float, float, str]]:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return [(st, en, _wrap_vi_subtitle(clean, width=48))]
    words = clean.split(" ")
    chunks: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            chunks.append(cur)
            cur = w
    if cur:
        chunks.append(cur)
    total_chars = max(1, sum(len(c) for c in chunks))
    dur = max(0.5, en - st)
    out: list[tuple[float, float, str]] = []
    t = st
    for i, ch in enumerate(chunks):
        part = dur * (len(ch) / total_chars)
        nxt = en if i == len(chunks) - 1 else (t + part)
        out.append((t, max(t + 0.25, nxt), _wrap_vi_subtitle(ch, width=48)))
        t = nxt
    return out


def _probe_duration(media_path: Path) -> float:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def _synth_one_tts(idx: int, sc: Scene) -> tuple[int, Path, Path, float]:
    mp3 = AUDIO_DIR / f"by_sid_{sc.sid}.mp3"
    srt = AUDIO_DIR / f"by_sid_{sc.sid}.srt"
    if not (mp3.is_file() and mp3.stat().st_size > 1000 and srt.is_file() and srt.stat().st_size > 10):
        # Reuse existing cached scene_*_{sid} audio if already synthesized in previous runs
        for cand_mp3 in sorted(AUDIO_DIR.glob(f"*_{sc.sid}.mp3")):
            cand_srt = cand_mp3.with_suffix(".srt")
            if cand_mp3.stat().st_size > 1000 and cand_srt.is_file() and cand_srt.stat().st_size > 10:
                mp3 = cand_mp3
                srt = cand_srt
                break
    if not (mp3.is_file() and mp3.stat().st_size > 1000 and srt.is_file() and srt.stat().st_size > 10):
        cmd = [
            "uvx",
            "--from",
            "edge-tts",
            "edge-tts",
            "--voice",
            VOICE,
            f"--rate={TTS_RATE}",
            "--text",
            sc.narration,
            "--write-media",
            str(mp3),
            "--write-subtitles",
            str(srt),
        ]
        for attempt in range(4):
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                if mp3.is_file() and mp3.stat().st_size > 1000 and srt.is_file() and srt.stat().st_size > 10:
                    break
            except subprocess.CalledProcessError:
                if attempt == 3:
                    raise
            mp3.unlink(missing_ok=True)
            srt.unlink(missing_ok=True)
            time.sleep(1.5 * (attempt + 1))
    dur = _probe_duration(mp3)
    return idx, mp3, srt, dur


def _parse_edge_srt(srt_path: Path) -> list[tuple[float, float, str]]:
    raw = srt_path.read_text(encoding="utf-8-sig").strip()
    blocks = re.split(r"\r?\n\r?\n+", raw)
    out: list[tuple[float, float, str]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), -1)
        if ts_idx < 0:
            continue
        left, right = lines[ts_idx].split("-->")
        st = _parse_srt_time(left)
        en = _parse_srt_time(right.split()[0])
        txt = " ".join(lines[ts_idx + 1 :])
        if txt:
            out.append((st, en, txt))
    return out


# ---------------- Pillow Frame Renderer ----------------

def _gradient_bg(w: int, h: int) -> Image.Image:
    strip = Image.new("RGB", (1, h))
    px = strip.load()
    for y in range(h):
        t = y / max(1, h - 1)
        if t < 0.65:
            k = t / 0.65
            r = int(9 + k * (17 - 9))
            g = int(13 + k * (24 - 13))
            b = int(22 + k * (39 - 22))
        else:
            k = (t - 0.65) / 0.35
            r = int(17 + k * (9 - 17))
            g = int(24 + k * (13 - 24))
            b = int(39 + k * (24 - 39))
        px[0, y] = (r, g, b)
    return strip.resize((w, h), resample=Image.Resampling.BILINEAR)


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
    max_width: int,
    line_gap: int = 6,
) -> int:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    x, y = pos
    for ln in lines:
        draw.text((x, y), ln, font=font, fill=fill)
        bb = draw.textbbox((x, y), ln, font=font)
        y = bb[3] + line_gap
    return y


def _render_custom_stage(sc: Scene) -> Image.Image:
    stage_w, stage_h = 1280, 720
    panel = Image.new("RGBA", (stage_w, stage_h), (15, 23, 42, 255))
    d = ImageDraw.Draw(panel)
    f_h1 = fnt(FONT_EXTRABOLD, 32)
    f_h2 = fnt(FONT_BOLD, 21)
    f_b = fnt(FONT_BODY, 17)
    f_bb = fnt(FONT_BODY_BOLD, 17)
    f_sm = fnt(FONT_BODY, 15)

    d.rounded_rectangle([0, 0, stage_w - 1, stage_h - 1], radius=16, fill=(13, 19, 34, 255), outline=(51, 65, 85, 255), width=2)
    d.rectangle([2, 2, stage_w - 3, 46], fill=(22, 31, 52, 255))
    for i, col in enumerate(("#ef4444", "#f59e0b", "#22c55e")):
        d.ellipse([18 + i * 22, 17, 30 + i * 22, 29], fill=col)

    def card(x: int, y: int, w: int, h: int, border: str = "#334155", fill: str = "#162036"):
        d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=fill, outline=border, width=2)

    if sc.visual_kind == "intro":
        d.text((100, 14), "AutoClip-VN v0.4.0 · Kiến trúc hoàn chỉnh cho Nhạc, Podcast & Review", font=f_sm, fill="#94a3b8")
        d.text((48, 72), "TỰ ĐỘNG HOÁ TỪ 1 VIDEO DÀI RA HÀNG LOẠT SHORTS & REELS", font=fnt(FONT_EXTRABOLD, 29), fill="#f8fafc")
        d.text((48, 114), "Cài gọn Native · AI Free 0 đồng · 8 Kiểu phụ đề Viral · MCP Server · OAuth YouTube 1-Click", font=f_b, fill="#94a3b8")
        cards = [
            ("VIRAL 1-N", "#ec4899", "AI Score + Heatmap", "Cắt 1 podcast/show thành nhiều clip ngắn + duyệt điểm Virality", "Hỗ trợ Split-Screen 2 người nói 9:16"),
            ("8 CAPTION KITS", "#38bdf8", "Hormozi · MrBeast", "Brand Kit màu/font chuẩn Be Vietnam Pro kèm Live Preview", "Tự đồng bộ cả Tab Tạo mới & Timeline Editor"),
            ("AUTO + MCP", "#22c55e", "OAuth + 10 Tools", "Kiểm tra Doctor 10/10, OAuth YouTube, Telegram & MCP Server", "Giám sát token AI & Free Tier ($0) 7/30 ngày"),
        ]
        for idx, (tag, col, badge, desc, note) in enumerate(cards):
            cx = 52 + idx * 402
            cy = 175
            card(cx, cy, 372, 485, border=col, fill="#0f172a")
            d.rounded_rectangle([cx + 22, cy + 22, cx + 220, cy + 56], radius=16, fill=col)
            d.text((cx + 36, cy + 28), tag, font=fnt(FONT_EXTRABOLD, 17), fill="#052e16" if col == "#22c55e" else "#ffffff")
            d.rounded_rectangle([cx + 22, cy + 78, cx + 350, cy + 295], radius=12, fill="#1e293b", outline="#334155")
            for bar_i in range(18):
                bh = int(35 + 115 * abs(math.sin((bar_i + idx * 2) * 0.72)))
                bx = cx + 42 + bar_i * 16
                d.rounded_rectangle([bx, cy + 188 - bh // 2, bx + 9, cy + 188 + bh // 2], radius=4, fill=col)
            d.rounded_rectangle([cx + 72, cy + 245, cx + 300, cy + 279], radius=10, fill="#0b1020", outline=col)
            d.text((cx + 88, cy + 251), badge, font=f_bb, fill="#f8fafc")
            _draw_wrapped(d, (cx + 24, cy + 318), desc, f_h2, "#f8fafc", 324, 6)
            _draw_wrapped(d, (cx + 24, cy + 415), note, f_sm, "#94a3b8", 324, 4)

    elif sc.visual_kind in ("showcase_music", "showcase_vocal"):
        if sc.visual_kind == "showcase_music":
            d.text((100, 14), "Thành phẩm thực tế (9:16): Hai đoạn ghép · Một đoạn hay · Lyric Video", font=f_sm, fill="#ec4899")
            d.text((48, 60), "3 ĐỊNH DẠNG NHẠC NGẮN CHỦ LỰC — XUẤT MP4 HOÀN CHỈNH TỰ ĐỘNG", font=fnt(FONT_EXTRABOLD, 27), fill="#f8fafc")
            items = [
                ("1. HAI ĐOẠN GHÉP (CHORUS)", "#ec4899", SHOWCASE_DIR / "pre_01_chorus_9x16.jpg", "Ghép 2 đoạn điệp khúc · Hook card 5s · Bám mặt"),
                ("2. MỘT ĐOẠN HAY (SINGLE)", "#38bdf8", SHOWCASE_DIR / "zoom_02_single_9x16.jpg", "Chọn 1 cao trào cô đọng · Phụ đề từng từ"),
                ("3. LYRIC VIDEO KARAOKE", "#a855f7", SHOWCASE_DIR / "pre_05_lyricvideo_9x16.jpg", "Nền động đập theo beat · Karaoke khớp nhạc gốc"),
            ]
        else:
            d.text((100, 14), "Thành phẩm thực tế (9:16): Đo nốt cao · So sánh 2 giọng · Top cao trào", font=f_sm, fill="#22c55e")
            d.text((48, 60), "3 TÍNH NĂNG PHÂN TÍCH THANH NHẠC & ĐỒ THỊ PIANO ĐỘC QUYỀN", font=fnt(FONT_EXTRABOLD, 27), fill="#f8fafc")
            items = [
                ("4. ĐO NỐT CAO (NOTCAO)", "#f59e0b", SHOWCASE_DIR / "pre_03_notcao_9x16.jpg", "Tách giọng MDX + đồ thị Swift-F0 trực tiếp"),
                ("5. SO SÁNH 2 GIỌNG (COMPARE)", "#22c55e", SHOWCASE_DIR / "zoom_06_compare_9x16.jpg", "2 đường cao độ xanh/đỏ đối đầu trên 1 trục"),
                ("6. TOP CAO TRÀO (TOPPEAKS)", "#ec4899", SHOWCASE_DIR / "pre_04_toppeaks_9x16.jpg", "Tự bắt nốt đỉnh & đếm ngược #3 -> #1"),
            ]
        for idx, (tag, col, img_path, caption) in enumerate(items):
            cx = 52 + idx * 402
            cy = 108
            card(cx, cy, 372, 592, border=col, fill="#0f172a")
            d.rounded_rectangle([cx + 16, cy + 14, cx + 356, cy + 48], radius=12, fill=col)
            d.text((cx + 26, cy + 21), tag, font=fnt(FONT_EXTRABOLD, 14), fill="#052e16" if col in ("#22c55e", "#f59e0b") else "#ffffff")
            thumb = Image.open(img_path).convert("RGB").resize((268, 476), resample=Image.Resampling.LANCZOS)
            tx = cx + (372 - 268) // 2
            ty = cy + 56
            panel.paste(thumb.convert("RGBA"), (tx, ty))
            d.rounded_rectangle([tx - 1, ty - 1, tx + 269, ty + 477], radius=6, outline="#334155", width=2)
            _draw_wrapped(d, (cx + 22, cy + 540), caption, f_sm, "#e2e8f0", 328, 4)

    elif sc.visual_kind == "showcase_viral":
        d.text((100, 14), "AutoClip-VN v0.4.0 · Mở rộng cho Podcast, Talkshow & Video dài hàng giờ", font=f_sm, fill="#38bdf8")
        d.text((48, 66), "CẮT VIRAL CLIPS 1-N · SPLIT-SCREEN 2 DIỄN GIẢ & HẬU KỲ TOÀN DIỆN", font=fnt(FONT_EXTRABOLD, 27), fill="#f8fafc")
        d.text((48, 108), "Không chỉ làm kênh Nhạc — Xử lý trọn vẹn từ Podcast dài đến Video tổng hợp đa tỉ lệ", font=f_b, fill="#94a3b8")
        cols = [
            (
                "7. VIRAL CLIPS (1-N)",
                "#ec4899",
                [
                    ("Quét cả video / chapters", "Cắt nhỏ podcast dài hàng giờ thành các cửa sổ tối ưu."),
                    ("Chấm điểm AI 0–10", "Đánh giá Virality, Hook mở đầu và Storytelling từng đoạn."),
                    ("Tự dự phòng Heatmap", "Không cần key LLM vẫn tự bắt đỉnh cao trào từ YouTube/RMS."),
                    ("Duyệt chọn trước render", "Chỉ render những đoạn bạn tick chọn — tiết kiệm thời gian."),
                ],
            ),
            (
                "8. SPLIT-SCREEN & ANALYZE",
                "#38bdf8",
                [
                    ("Chia đôi 2 người nói", "Tự nhận diện 2 khuôn mặt, xếp nửa trên + nửa dưới 9:16."),
                    ("Phụ đề tránh đè mặt", "Đẩy subtitle về đúng đường chia giữa cho podcast đối thoại."),
                    ("Chế độ Phân tích (Analyze)", "Tải nguồn, tách lời, đo nốt cao trước mà chưa cần xuất video."),
                    ("Nạp sẵn .SRT / .VTT", "Thả phụ đề có sẵn giúp bỏ qua hoàn toàn bước STT AI."),
                ],
            ),
            (
                "HẬU KỲ & ĐA NỀN TẢNG",
                "#22c55e",
                [
                    ("Xuất 4 tỉ lệ 1-Click", "Cùng 1 bản nháp xuất ngay 9:16, 4:5, 1:1 và 16:9 ngang."),
                    ("8 Preset + Brand Kit", "Hormozi, MrBeast Pop, Box Highlight, Karaoke Neon đồng bộ."),
                    ("Dịch lời & Voiceover", "Dịch phụ đề song ngữ, ghép nhạc nền, chuẩn âm -16 LUFS."),
                    ("Tự kiểm duyệt QA", "Kiểm tra khung hình đen, lệch tiếng, tràn chữ trong qa.json."),
                ],
            ),
        ]
        for idx, (head, col, bullets) in enumerate(cols):
            cx = 48 + idx * 404
            cy = 152
            card(cx, cy, 376, 540, border=col, fill="#0f172a")
            d.rounded_rectangle([cx + 20, cy + 18, cx + 356, cy + 56], radius=12, fill=col)
            d.text((cx + 34, cy + 25), head, font=fnt(FONT_EXTRABOLD, 17), fill="#052e16" if col == "#22c55e" else "#ffffff")
            by = cy + 74
            for bh, bd in bullets:
                d.rounded_rectangle([cx + 18, by, cx + 358, by + 104], radius=10, fill="#141e33", outline="#334155")
                d.text((cx + 32, by + 10), bh, font=f_bb, fill="#f8fafc")
                _draw_wrapped(d, (cx + 32, by + 36), bd, f_sm, "#cbd5e1", 312, 4)
                by += 114

    elif sc.visual_kind == "releases":
        d.text((100, 14), "github.com/nkthienai-lucky/autoclip-vn/releases/tag/v0.4.0", font=f_sm, fill="#38bdf8")
        d.text((48, 72), "Release v0.4.0 · Chọn đúng bộ cài Native cho hệ điều hành", font=f_h1, fill="#f8fafc")
        rows = [
            ("Windows 10 / 11 (Khuyên dùng)", "AutoClip-VN-Setup-win-x64.exe", "182.3 MB", "Wizard 1-click · Chọn gói Lite / Full / Custom · Không nháy console", "#ec4899", "KHUYÊN DÙNG"),
            ("Windows Portable (Không cần cài)", "AutoClip-VN-win-x64.zip", "260.7 MB", "Giải nén ra thư mục hoặc USB và chạy trực tiếp AutoClip-VN.exe", "#38bdf8", "PORTABLE"),
            ("macOS Apple Silicon (M1 – M4)", "AutoClip-VN-macos-arm64.dmg", "284.7 MB", "Mở file .dmg → kéo biểu tượng AutoClip-VN.app vào Applications", "#22c55e", "MAC APP"),
            ("Linux x86_64", "AutoClip-VN-linux-x64.tar.gz", "370.7 MB", "Giải nén và chạy ./AutoClip-Studio.sh (kèm Python 3.12 + FFmpeg)", "#f59e0b", "TAR.GZ"),
        ]
        for idx, (os_lbl, fname, sz, desc, col, tag) in enumerate(rows):
            ry = 144 + idx * 132
            card(48, ry, 1184, 114, border=col if idx == 0 else "#334155", fill="#131d31" if idx == 0 else "#0f172a")
            d.rounded_rectangle([72, ry + 18, 224, ry + 48], radius=12, fill=col)
            d.text((84, ry + 22), tag, font=fnt(FONT_BOLD, 14), fill="#052e16" if col in ("#22c55e", "#f59e0b") else "#ffffff")
            d.text((242, ry + 18), fname, font=fnt(FONT_BOLD, 22), fill="#f8fafc")
            d.text((1046, ry + 20), sz, font=fnt(FONT_EXTRABOLD, 22), fill=col)
            d.text((72, ry + 64), f"{os_lbl}  —  {desc}", font=f_b, fill="#cbd5e1")

    elif sc.visual_kind == "installer":
        d.text((100, 14), "AutoClip-VN-Setup-win-x64.exe — Trình cài đặt v0.4.0", font=f_sm, fill="#94a3b8")
        card(120, 72, 1040, 608, border="#38bdf8", fill="#0f172a")
        d.rectangle([122, 74, 1158, 142], fill="#1e293b")
        d.text((156, 94), "Setup - AutoClip-VN 0.4.0 · Select Components", font=f_h2, fill="#f8fafc")
        d.text((156, 162), "Thư mục cài đặt: %LOCALAPPDATA%\\AutoClip-VN  (Không cần quyền Administrator)", font=f_sm, fill="#38bdf8")

        d.rounded_rectangle([156, 198, 1124, 254], radius=10, fill="#162036", outline="#ec4899", width=2)
        d.text((174, 214), "Kiểu cài:   [●] Gọn nhẹ (Lite - Khuyên dùng)    [ ] Đầy đủ offline (Full)    [ ] Tuỳ chọn (Custom)", font=f_bb, fill="#f8fafc")

        comps = [
            (True, "AutoClip Studio v0.4.0 + FFmpeg + MCP + Doctor + OAuth/Telegram", "182.3 MB · Lõi bắt buộc", "#22c55e"),
            (False, "Tách giọng & Đo nốt AI offline (ONNX CPU — không cần internet)", "~140 MB (Gói Full)", "#38bdf8"),
            (False, "Nhận lời Whisper offline (faster-whisper — dự phòng khi không dùng Groq)", "~240 MB (Gói Full)", "#38bdf8"),
            (False, "Modal Serverless GPU SDK (bật GPU đám mây $30 free/tháng)", "~25 MB (Tuỳ chọn)", "#f59e0b"),
        ]
        for idx, (chk, name, meta, col) in enumerate(comps):
            cy = 276 + idx * 80
            d.rounded_rectangle([156, cy, 1124, cy + 66], radius=10, fill="#141e33", outline="#334155")
            box = "[✓]" if chk else "[  ]"
            d.text((176, cy + 12), f"{box}  {name}", font=f_bb if chk else f_b, fill="#f8fafc" if chk else "#cbd5e1")
            d.text((226, cy + 40), meta, font=f_sm, fill=col)

        d.rounded_rectangle([948, 616, 1124, 658], radius=10, fill="#ec4899")
        d.text((982, 626), "Next / Install →", font=f_bb, fill="#ffffff")
        d.text((156, 626), "Mẹo: Cài bản Lite trong 10 giây — vào Settings vẫn bấm cài thêm từng Add-on được ngay!", font=f_sm, fill="#94a3b8")

    elif sc.visual_kind == "api_keys":
        d.text((100, 14), "Hướng dẫn tạo 2 API Key miễn phí chính hãng (Không cần thẻ)", font=f_sm, fill="#38bdf8")
        card(48, 76, 574, 598, border="#ec4899", fill="#11192e")
        d.rounded_rectangle([74, 102, 340, 140], radius=14, fill="#ec4899")
        d.text((92, 109), "1. GROQ FREE (STT + LLM)", font=f_bb, fill="#ffffff")
        d.text((74, 158), "Truy cập: https://console.groq.com/keys", font=f_bb, fill="#38bdf8")
        g_steps = [
            "1. Đăng nhập nhanh bằng tài khoản Google.",
            "2. Bấm 'Create API Key' → đặt tên 'autoclip-vn'.",
            "3. Copy khóa bắt đầu bằng gsk_... (chỉ hiện 1 lần).",
            "4. Hạn mức miễn phí: ~2 giờ audio/ngày, tốc độ siêu nhanh.",
            "5. Dùng cho whisper-large-v3-turbo (STT) & Llama 3.3 (LLM).",
        ]
        y0 = 212
        for st in g_steps:
            y0 = _draw_wrapped(d, (74, y0), st, f_b, "#e2e8f0", 520, 12) + 8
        d.rounded_rectangle([74, 572, 596, 642], radius=10, fill="#0b1020", outline="#ec4899")
        d.text((92, 586), "Ví dụ khóa:  gsk_4xA9bK2...demoKey", font=f_bb, fill="#f472b6")
        d.text((92, 614), "→ Chọn STT 'Groq Free' + whisper-large-v3-turbo", font=f_sm, fill="#94a3b8")

        card(658, 76, 574, 598, border="#22c55e", fill="#11192e")
        d.rounded_rectangle([684, 102, 986, 140], radius=14, fill="#22c55e")
        d.text((700, 109), "2. GOOGLE AI STUDIO (LLM)", font=f_bb, fill="#052e16")
        d.text((684, 158), "Truy cập: https://aistudio.google.com/apikey", font=f_bb, fill="#4ade80")
        a_steps = [
            "1. Mở Google AI Studio bằng Gmail bất kỳ.",
            "2. Bấm 'Create API key' → chọn dự án mặc định.",
            "3. Copy khóa bắt đầu bằng AIzaSy...",
            "4. Free Tier ổn định với model gemini-2.5-flash.",
            "5. Dùng chấm điểm Viral 1→N, viết tiêu đề, caption & dịch lời.",
        ]
        y1 = 212
        for st in a_steps:
            y1 = _draw_wrapped(d, (684, y1), st, f_b, "#e2e8f0", 520, 12) + 8
        d.rounded_rectangle([684, 572, 1206, 642], radius=10, fill="#0b1020", outline="#22c55e")
        d.text((702, 586), "Ví dụ khóa:  AIzaSyB9x...demoKey", font=f_bb, fill="#4ade80")
        d.text((702, 614), "→ Chọn LLM 'Google Gemini' + gemini-2.5-flash", font=f_sm, fill="#94a3b8")

    elif sc.visual_kind == "oauth":
        d.text((100, 14), "Google OAuth 1-Click + PKCE & Telegram Bot 2 chiều", font=f_sm, fill="#22c55e")
        steps = [
            ("BƯỚC 1: Studio Settings", "#ec4899", "Bấm nút\n'Kết nối Google (1-Click)'\ntrong Tab Cài đặt"),
            ("BƯỚC 2: Đăng nhập Gmail", "#38bdf8", "Chọn tài khoản kênh\nYouTube Shorts &\ncấp quyền Google Sheets"),
            ("BƯỚC 3: Tự làm mới Token", "#22c55e", "Lưu refresh_token cục bộ\nchạy auto-publish dài hạn\nvà ghi log Sheets"),
        ]
        for idx, (hd, col, desc) in enumerate(steps):
            sx = 56 + idx * 404
            card(sx, 96, 360, 275, border=col, fill="#111a30")
            d.rounded_rectangle([sx + 20, 118, sx + 340, 160], radius=10, fill=col)
            d.text((sx + 34, 127), hd, font=f_bb, fill="#ffffff" if col != "#22c55e" else "#052e16")
            y0 = 188
            for line in desc.split("\n"):
                d.text((sx + 28, y0), line, font=f_h2, fill="#f8fafc")
                y0 += 36
            if idx < 2:
                d.text((sx + 370, 212), "→", font=fnt(FONT_EXTRABOLD, 36), fill="#94a3b8")

        card(56, 404, 1168, 270, border="#334155", fill="#0f172a")
        d.text((84, 426), "Telegram Bot 2 chiều (@BotFather): Điều khiển Studio từ điện thoại", font=f_h2, fill="#38bdf8")
        t_rows = [
            ("1. Tạo Bot:", "Nhắn /newbot cho @BotFather trên Telegram → nhận Bot Token."),
            ("2. Ghép đôi 1-Click:", "Dán Token vào Studio → Kết nối Bot → bấm 'Tạo link ghép đôi' → nhấn Start."),
            ("3. Lệnh hỗ trợ:", "/clip, /viral, /notcao, /lyric, /discover, /queue, /publish, /status."),
        ]
        ty = 478
        for k, v in t_rows:
            d.text((84, ty), k, font=f_bb, fill="#ec4899")
            d.text((280, ty), v, font=f_b, fill="#e2e8f0")
            ty += 46
        d.text((84, 628), "Mẹo bảo mật: Hệ thống chỉ nhận lệnh từ Telegram Chat ID đã ghép đôi thành công.", font=f_sm, fill="#4ade80")

    elif sc.visual_kind == "mcp":
        d.text((100, 14), "MCP Server (Model Context Protocol) — Điều khiển Studio bằng Agent AI", font=f_sm, fill="#38bdf8")
        card(48, 76, 560, 598, border="#38bdf8", fill="#0f172a")
        d.text((74, 102), "1. Khai báo 4 dòng vào Claude / Cursor / Antigravity", font=f_h2, fill="#38bdf8")
        d.rounded_rectangle([74, 148, 582, 345], radius=12, fill="#090d16", outline="#334155")
        cfg_lines = [
            '{',
            '  "mcpServers": {',
            '    "autoclip-vn": {',
            '      "command": "autoclip-vn",',
            '      "args": ["mcp"]',
            '    }',
            '  }',
            '}',
        ]
        cy = 164
        for ln in cfg_lines:
            d.text((94, cy), ln, font=f_bb, fill="#bae6fd")
            cy += 22
        d.text((74, 370), "Resources có sẵn:", font=f_bb, fill="#ec4899")
        for r_idx, res in enumerate([
            "• autoclip://concepts  (8 kiểu dựng + tham số)",
            "• autoclip://brand-kits  (danh sách Brand Kit)",
            "• autoclip://usage/ai  (thống kê token & chi phí)",
        ]):
            d.text((74, 404 + r_idx * 34), res, font=f_b, fill="#e2e8f0")
        d.rounded_rectangle([74, 526, 582, 646], radius=12, fill="#162036", outline="#22c55e")
        d.text((92, 542), "Ví dụ ra lệnh bằng câu tiếng Việt:", font=f_bb, fill="#4ade80")
        _draw_wrapped(
            d,
            (92, 574),
            '"Tìm 3 podcast khởi nghiệp mới, cắt viral 1→N bằng Brand Kit hormozi-pink và báo chi phí AI."',
            f_b,
            "#f8fafc",
            470,
            6,
        )

        card(638, 76, 594, 598, border="#ec4899", fill="#111a30")
        d.text((664, 102), "2. 10 Công cụ MCP (Tools) chuẩn JSON-RPC 2.0", font=f_h2, fill="#ec4899")
        tools = [
            ("list_concepts / get_brand_kits", "Đọc 8 kiểu dựng & bộ nhận diện đang cấu hình"),
            ("discover_videos", "Tìm & chấm điểm video YouTube (HTTPS an toàn)"),
            ("create_job / get_job_status", "Xếp hàng đợi dựng mới & theo dõi tiến độ/lỗi"),
            ("list_clip_candidates", "Xem danh sách clip 1→N AI đã chấm điểm"),
            ("render_clip_candidates", "Duyệt & render các clip chọn lọc (atomic claim)"),
            ("get_ai_usage_summary", "Thống kê token LLM, phút STT & chi phí Free Tier"),
            ("run_doctor & get_job_log", "Chẩn đoán 10 hạng mục & đọc nhật ký từ xa"),
        ]
        ty = 152
        for tname, tdesc in tools:
            d.rounded_rectangle([664, ty, 1206, ty + 64], radius=8, fill="#0b1020", outline="#334155")
            d.text((680, ty + 8), tname, font=f_bb, fill="#38bdf8")
            d.text((680, ty + 34), tdesc, font=f_sm, fill="#cbd5e1")
            ty += 72

    elif sc.visual_kind == "summary":
        d.text((100, 14), "AutoClip-VN v0.4.0 · Lộ trình chuẩn 0 đồng hoàn chỉnh", font=f_sm, fill="#22c55e")
        d.text((54, 74), "TỔNG KẾT 4 BƯỚC CHẠY HỆ THỐNG TỰ ĐỘNG v0.4.0", font=fnt(FONT_EXTRABOLD, 30), fill="#f8fafc")
        steps = [
            ("BƯỚC 1", "Cài Lite + Chạy Doctor", "Tải Setup .exe (182.3 MB) / .dmg / .tar.gz. Mở Settings bấm Kiểm tra Doctor cho cả 10 mục đạt màu xanh.", "#ec4899"),
            ("BƯỚC 2", "Key 0đ & Model chính hãng", "Lấy key Groq Free (gsk_...) + Gemini (AIza...), chọn model từ dropdown và theo dõi AI Usage = $0.", "#38bdf8"),
            ("BƯỚC 3", "Brand Kit + OAuth 1-Click", "Bật 1 trong 8 Preset chữ Viral, kết nối Google OAuth (YouTube Shorts + Sheets) & ghép Telegram Bot.", "#22c55e"),
            ("BƯỚC 4", "1→N · Split-Screen · MCP", "Tìm nguồn, cắt Viral 1→N, chỉnh Timeline Editor đa tỉ lệ, mở rộng Add-ons hoặc nối MCP Server / n8n.", "#f59e0b"),
        ]
        for idx, (st_lbl, head, body, col) in enumerate(steps):
            cx = 54 + (idx % 2) * 596
            cy = 142 + (idx // 2) * 260
            card(cx, cy, 572, 236, border=col, fill="#0f172a")
            d.rounded_rectangle([cx + 24, cy + 22, cx + 146, cy + 56], radius=14, fill=col)
            d.text((cx + 42, cy + 28), st_lbl, font=f_bb, fill="#ffffff" if col not in ("#22c55e", "#f59e0b") else "#052e16")
            d.text((cx + 164, cy + 27), head, font=fnt(FONT_BOLD, 21), fill="#f8fafc")
            _draw_wrapped(d, (cx + 24, cy + 78), body, f_b, "#cbd5e1", 520, 10)
        d.text((54, 672), "GitHub Releases v0.4.0:  https://github.com/nkthienai-lucky/autoclip-vn/releases/tag/v0.4.0", font=f_bb, fill="#38bdf8")

    return panel.convert("RGB")


def _render_ui_stage(sc: Scene) -> Image.Image:
    stage_w, stage_h = 1280, 720
    shot_path = SHOTS_DIR / sc.shot_name
    shot = Image.open(shot_path).convert("RGBA").resize((stage_w, stage_h), resample=Image.Resampling.LANCZOS)
    overlay = Image.new("RGBA", (stage_w, stage_h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    f_tag = fnt(FONT_BODY_BOLD, 16)
    sx = stage_w / 1600.0
    sy = stage_h / 900.0

    for c in sc.callouts:
        x1 = int(c.x * sx)
        y1 = int(c.y * sy)
        x2 = int((c.x + c.w) * sx)
        y2 = int((c.y + c.h) * sy)
        col_hex = c.color.lstrip("#")
        rgb = tuple(int(col_hex[i : i + 2], 16) for i in (0, 2, 4))
        od.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=(*rgb, 26), outline=(*rgb, 235), width=4)
        bb = od.textbbox((0, 0), c.label, font=f_tag)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        lx_raw = c.label_x if c.label_x is not None else c.x
        lx = max(6, min(stage_w - tw - 28, int(lx_raw * sx)))
        if c.label_pos == "bottom":
            ly = min(stage_h - th - 16, y2 + 6)
        else:
            ly = y1 - th - 18 if y1 > th + 24 else y1 + 8
        od.rounded_rectangle([lx, ly, lx + tw + 22, ly + th + 12], radius=10, fill=(*rgb, 240))
        txt_col = (5, 46, 22, 255) if c.color.lower() in ("#22c55e", "#f59e0b") else (255, 255, 255, 255)
        od.text((lx + 11, ly + 5), c.label, font=f_tag, fill=txt_col)

    composed = Image.alpha_composite(shot, overlay).convert("RGB")
    d = ImageDraw.Draw(composed)
    d.rounded_rectangle([0, 0, stage_w - 1, stage_h - 1], radius=12, outline="#334155", width=3)
    return composed


def _render_scene_frame(idx: int, sc: Scene, total_scenes: int) -> Path:
    out_png = FRAMES_DIR / f"frame_{idx:02d}_{sc.sid}.png"
    img = _gradient_bg(1920, 1080)
    d = ImageDraw.Draw(img)

    f_logo = fnt(FONT_EXTRABOLD, 20)
    f_chap = fnt(FONT_BOLD, 18)
    f_title = fnt(FONT_EXTRABOLD, 28)
    f_sub = fnt(FONT_BODY, 17)
    f_side_h = fnt(FONT_BOLD, 19)
    f_side_b = fnt(FONT_BODY, 16)
    f_tip = fnt(FONT_BODY_BOLD, 15)

    # Top Header Bar
    d.rectangle([0, 0, 1920, 140], fill="#090e1a")
    d.line([0, 140, 1920, 140], fill="#1e293b", width=2)

    d.rounded_rectangle([44, 16, 304, 54], radius=16, fill="#ec4899")
    d.text((62, 22), f"AUTOCLIP-VN {APP_VERSION}", font=f_logo, fill="#ffffff")

    d.rounded_rectangle([320, 16, 780, 54], radius=16, fill="#1e293b", outline="#38bdf8", width=2)
    d.text((338, 24), sc.chapter_title, font=f_chap, fill="#38bdf8")

    # 10-segment progress bar on top right
    seg_x0 = 1280
    seg_w = 44
    for ci in range(len(CHAPTER_TITLES)):
        x1 = seg_x0 + ci * (seg_w + 6)
        col = "#ec4899" if ci == sc.chapter_idx else ("#22c55e" if ci < sc.chapter_idx else "#1e293b")
        d.rounded_rectangle([x1, 24, x1 + seg_w, 38], radius=5, fill=col)
    d.text((1814, 20), f"{idx:02d}/{total_scenes:02d}", font=f_chap, fill="#cbd5e1")

    d.text((44, 64), sc.title, font=f_title, fill="#f8fafc")
    d.text((44, 102), sc.subtitle_line, font=f_sub, fill="#94a3b8")

    stage_img = _render_ui_stage(sc) if sc.visual_kind == "ui" else _render_custom_stage(sc)
    stage_img = stage_img.resize((1216, 684), resample=Image.Resampling.LANCZOS)
    img.paste(stage_img, (44, 156))

    # Right Info Sidebar (x=1284..1876, y=156..840)
    d.rounded_rectangle([1284, 156, 1876, 840], radius=16, fill="#0f172a", outline="#1e293b", width=2)
    d.rounded_rectangle([1284, 156, 1876, 208], radius=16, fill="#162036")
    d.text((1308, 170), "ĐIỂM CẦN NHỚ TRONG BƯỚC NÀY", font=f_side_h, fill="#38bdf8")

    by = 220
    for b_idx, (bh, bd) in enumerate(sc.bullets):
        est_lines = max(2, len(bd) // 39 + 1)
        card_h = min(132, 46 + est_lines * 22)
        d.rounded_rectangle([1306, by, 1854, by + card_h], radius=12, fill="#131c31", outline="#334155")
        d.rounded_rectangle([1322, by + 11, 1350, by + 39], radius=14, fill="#ec4899")
        d.text((1331, by + 14), str(b_idx + 1), font=f_side_h, fill="#ffffff")
        d.text((1364, by + 13), bh, font=f_side_h, fill="#f8fafc")
        _draw_wrapped(d, (1364, by + 42), bd, f_side_b, "#cbd5e1", 470, 5)
        by += card_h + 10

    if sc.footer_tip:
        d.rounded_rectangle([1306, 766, 1854, 826], radius=10, fill="#172554", outline="#38bdf8")
        _draw_wrapped(d, (1320, 774), sc.footer_tip, f_tip, "#bae6fd", 516, 4)

    img.save(out_png, quality=95)
    return out_png


def _encode_scene_clip(idx: int, sc: Scene, frame_png: Path, mp3: Path, dur: float) -> Path:
    clip_mp4 = CLIPS_DIR / f"clip_{idx:02d}_{sc.sid}.mp4"
    total_dur = dur + BREATH_PAD
    fade_out_st = max(0.2, total_dur - 0.28)
    vf = f"fps=30,format=yuv420p,fade=t=in:st=0:d=0.25,fade=t=out:st={fade_out_st:.3f}:d=0.28"
    af = f"apad=whole_dur={total_dur:.3f}"
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-framerate",
        "30",
        "-i",
        str(frame_png),
        "-i",
        str(mp3),
        "-t",
        f"{total_dur:.3f}",
        "-vf",
        vf,
        "-af",
        af,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        str(clip_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return clip_mp4


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Dựng video hướng dẫn sử dụng AutoClip-VN (Full HD 1080p + TTS tiếng Việt).")
    ap.add_argument("--version", default=APP_VERSION, help="Nhãn phiên bản xuất file (mặc định đọc từ autoclip_vn)")
    ap.add_argument("--shots-dir", type=Path, default=SHOTS_DIR, help="Thư mục chứa 18 ảnh chụp UI PNG")
    ap.add_argument("--showcase-dir", type=Path, default=SHOWCASE_DIR, help="Thư mục chứa 6 ảnh thành phẩm 9:16 JPG")
    ap.add_argument("--work-dir", type=Path, default=WORK_ROOT, help="Thư mục lưu audio/frames/clips tạm")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Thư mục xuất video MP4, SRT, chapters")
    ap.add_argument("--write-doc-script", action="store_true", help="Cập nhật thêm file docs/tutorial-script.md")
    ap.add_argument("--frames-only", action="store_true", help="Chỉ render 26 frame PNG để kiểm tra bố cục (không gọi TTS/FFmpeg)")
    ap.add_argument("--qa-frames", action="store_true", help="Tự trích 6 khung hình QA từ video MP4 sau khi render xong")
    return ap.parse_args()


def main() -> None:
    global APP_VERSION, SHOTS_DIR, SHOWCASE_DIR, AUDIO_DIR, FRAMES_DIR, CLIPS_DIR, OUT_DIR
    args = _parse_args()
    APP_VERSION = args.version if str(args.version).startswith("v") else f"v{args.version}"
    SHOTS_DIR = args.shots_dir
    SHOWCASE_DIR = args.showcase_dir
    work_root = args.work_dir
    AUDIO_DIR = work_root / "audio"
    FRAMES_DIR = work_root / "frames"
    CLIPS_DIR = work_root / "clips"
    OUT_DIR = args.out_dir
    for d in (AUDIO_DIR, FRAMES_DIR, CLIPS_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.frames_only:
        print(f"Rendering {len(SCENES)} preview PNG frames into {FRAMES_DIR}...")
        for i, sc in enumerate(SCENES, start=1):
            p = _render_scene_frame(i, sc, len(SCENES))
            print("Frame:", p.name)
        print(f"FRAMES_OK ({len(SCENES)} frames)")
        return

    print(f"Synthesizing TTS for {len(SCENES)} scenes using {VOICE} (rate={TTS_RATE})...")
    tts_results: dict[int, tuple[Path, Path, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_synth_one_tts, i + 1, sc) for i, sc in enumerate(SCENES)]
        for fut in concurrent.futures.as_completed(futs):
            idx, mp3, srt, dur = fut.result()
            tts_results[idx] = (mp3, srt, dur)

    total_est = sum(tts_results[i + 1][2] + BREATH_PAD for i in range(len(SCENES)))
    print(f"Total audio duration across {len(SCENES)} scenes: {total_est:.1f}s ({total_est/60:.2f} min)")

    master_cues: list[tuple[float, float, str]] = []
    chapters: list[tuple[float, str]] = []
    seen_chapters: set[int] = set()
    scene_timestamps: list[tuple[float, float, Scene]] = []
    cursor = 0.0

    for i, sc in enumerate(SCENES, start=1):
        mp3, srt_path, dur = tts_results[i]
        sc_start = cursor
        if sc.chapter_idx not in seen_chapters:
            seen_chapters.add(sc.chapter_idx)
            chapters.append((cursor, CHAPTER_TITLES[sc.chapter_idx]))
        for st, en, txt in _parse_edge_srt(srt_path):
            abs_st = cursor + st
            abs_en = min(cursor + dur + 0.12, cursor + en)
            if abs_en <= abs_st:
                abs_en = abs_st + 0.5
            master_cues.extend(_split_cue_chunks(abs_st, abs_en, txt, max_chars=84))
        cursor += dur + BREATH_PAD
        scene_timestamps.append((sc_start, cursor, sc))

    for j in range(len(master_cues) - 1):
        st, en, txt = master_cues[j]
        nxt_st = master_cues[j + 1][0]
        if en > nxt_st - 0.03:
            master_cues[j] = (st, max(st + 0.15, nxt_st - 0.03), txt)

    srt_out = OUT_DIR / f"AutoClip-VN-{APP_VERSION}-Huong-Dan-10p.srt"
    srt_lines = [f"{cid}\n{_fmt_srt_time(st)} --> {_fmt_srt_time(en)}\n{txt}\n" for cid, (st, en, txt) in enumerate(master_cues, start=1)]
    srt_out.write_text("\n".join(srt_lines), encoding="utf-8")
    print("Wrote SRT:", srt_out)

    chap_text = "\n".join(f"{_fmt_chapter_time(ts)} {title}" for ts, title in chapters) + "\n"
    (OUT_DIR / f"chapters-{APP_VERSION}.txt").write_text(chap_text, encoding="utf-8")
    (OUT_DIR / "chapters.txt").write_text(chap_text, encoding="utf-8")
    print("Chapters:\n" + chap_text.strip())

    # Export full Markdown script with real timestamps
    md_lines = [
        f"# Kịch bản Video Hướng Dẫn Sử Dụng AutoClip-VN {APP_VERSION}",
        "",
        f"- **Thời lượng:** {_fmt_chapter_time(cursor)} ({cursor:.1f}s)",
        f"- **Giọng đọc TTS:** `{VOICE}` (`rate={TTS_RATE}`)",
        "",
        "## Mốc thời gian (YouTube Chapters)",
        "",
    ]
    for ts, title in chapters:
        md_lines.append(f"- `{_fmt_chapter_time(ts)}` — {title}")
    md_lines.extend(["", "## Chi tiết từng phân cảnh", ""])
    cur_ch = -1
    for idx, (st, en, sc) in enumerate(scene_timestamps, start=1):
        if sc.chapter_idx != cur_ch:
            cur_ch = sc.chapter_idx
            md_lines.append(f"### Chương {sc.chapter_idx + 1}: {CHAPTER_TITLES[sc.chapter_idx]}")
            md_lines.append("")
        md_lines.append(f"#### Cảnh {idx:02d} [{_fmt_chapter_time(st)} – {_fmt_chapter_time(en)}]: {sc.title}")
        md_lines.append(f"- **Visual:** `{sc.shot_name or sc.visual_kind}`")
        md_lines.append(f"- **Lời đọc:** {sc.narration}")
        md_lines.append("")
    md_content = "\n".join(md_lines)
    script_out = OUT_DIR / f"AutoClip-VN-{APP_VERSION}-Huong-Dan-Script.md"
    script_out.write_text(md_content, encoding="utf-8")
    if args.write_doc_script:
        DOC_SCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DOC_SCRIPT_PATH.write_text(md_content, encoding="utf-8")
        print("Updated doc script:", DOC_SCRIPT_PATH)
    print("Wrote Script:", script_out)

    print("Rendering 1920x1080 annotated PNG frames...")
    frame_paths: dict[int, Path] = {}
    for i, sc in enumerate(SCENES, start=1):
        frame_paths[i] = _render_scene_frame(i, sc, len(SCENES))

    print("Encoding scene MP4 clips in parallel...")
    clip_paths: dict[int, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(_encode_scene_clip, i, sc, frame_paths[i], tts_results[i][0], tts_results[i][2]): i
            for i, sc in enumerate(SCENES, start=1)
        }
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            clip_paths[idx] = fut.result()

    concat_list = work_root / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{clip_paths[i]}'" for i in range(1, len(SCENES) + 1)) + "\n",
        encoding="utf-8",
    )

    raw_concat = work_root / "concat_raw.mp4"
    print("Concatenating scene clips...")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(raw_concat),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    final_mp4 = OUT_DIR / f"AutoClip-VN-{APP_VERSION}-Huong-Dan-10p.mp4"
    print("Burning Vietnamese subtitles & normalizing voice loudness...")
    srt_escaped = str(srt_out).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    fonts_escaped = str(ROOT / "assets/fonts").replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    sub_filter = (
        f"subtitles='{srt_escaped}':fontsdir='{fonts_escaped}':"
        "force_style='FontName=Be Vietnam Pro,FontSize=14,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00080C16,BackColour=&HB0080C16,BorderStyle=4,Outline=1,Shadow=0,MarginV=16'"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_concat),
            "-vf",
            sub_filter,
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            str(final_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if args.qa_frames:
        qa_dir = work_root / "qa_frames"
        qa_dir.mkdir(parents=True, exist_ok=True)
        for ts in (10, 60, 90, 120, 148, int(max(10, cursor - 25))):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(ts),
                    "-i",
                    str(final_mp4),
                    "-vframes",
                    "1",
                    str(qa_dir / f"qa_{ts}s.png"),
                    "-loglevel",
                    "error",
                ],
                check=True,
            )
        print("Extracted QA keyframes into:", qa_dir)

    final_dur = _probe_duration(final_mp4)
    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE: {final_mp4} | duration={final_dur:.2f}s ({final_dur/60:.2f} min) | size={size_mb:.1f} MB")


if __name__ == "__main__":
    main()
