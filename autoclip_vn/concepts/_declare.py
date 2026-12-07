"""Khai báo (nhẹ) các concept có sẵn. Concept mới: thêm một lệnh `register(Concept(...))` ở đây."""

from __future__ import annotations

from ..aspects import RATIOS
from ..models import CAPTION_STYLES
from ..settings import WHISPER
from ._audio_opts import AUDIO_OPTIONS, TRANS_OPTIONS
from .registry import Concept, OptionSpec as O, register

_INGEST = ("1_nap_nguon", "2_phan_tich_nhac", "3_bo_vien_den", "4_lap_chi_muc_loi")
_MAKE = (*_INGEST, "5_chon_doan", "6_cat_canh_tim_mat", "7_loi_bai_hat", "translate_subs", "8_llm_viet_chu",
         "voiceover", "9_do_hoa_sub", "10_render", "audio_final", "11_qa_bia")

_WHISPER = tuple(sorted(WHISPER))
_DURATION = lambda d: O("duration", "Độ dài (giây)", "num", d, 10, 120)  # noqa: E731
_BRAND = O("brand", "Tên kênh trên khung", "str", None, hi=80)


def _make_opts(*, segments: bool) -> tuple[O, ...]:
    return (
        *((O("segments", "Số đoạn ghép", "int", 2, 1, 4),) if segments else ()),
        O("start", "Điểm bắt đầu (giây)", "num", None, 0, 86400, help="Để trống = tự chọn"),
        O("layout", "Bố cục", "enum", "auto", choices=("auto", "fill", "stack"),
          help="auto = tự chọn; fill = crop dọc kín; stack = video + nền mờ"),
        O("style", "Kiểu phụ đề", "enum", "classic", choices=CAPTION_STYLES),
        O("brand_kit_id", "Brand Kit ID", "str", None, hi=64),
        O("custom_srt", "Phụ đề riêng (.srt/.vtt)", "str", None, hi=500),
        O("multi_layout", "Bố cục nhiều người", "enum", "stack", choices=("auto", "split", "stack", "follow")),
        O("aspect", "Tỉ lệ khung hình", "enum", "9:16", choices=RATIOS),
        O("lyrics", "Lời bài hát", "bool", True),
        O("whisper_model", "Model nhận lời", "enum", None, choices=_WHISPER, help="Để trống = theo Cài đặt"),
        _BRAND,
        O("tagline", "Dòng nhỏ dưới tên kênh", "str", None, hi=120),
        O("collection", "COLLECTION # (tuỳ chọn)", "int", None, 1, 9999),
        O("card_dark", "Vế đầu thẻ hook", "str", None, hi=200),
        O("card_highlight", "Vế sau thẻ hook", "str", None, hi=200),
        O("hook_seconds", "Thời lượng thẻ hook (giây)", "num", None, 2, 10),
    )


register(Concept(
    "chorus", "Hai đoạn ghép (điệp khúc đầu + cuối)", _MAKE,
    (_DURATION(50), *_make_opts(segments=True), *AUDIO_OPTIONS, *TRANS_OPTIONS),
    "autoclip_vn.concepts.chorus", description="Kiểu kênh âm nhạc: 2 phần có tiêu đề riêng, hook card 5 giây."))
register(Concept(
    "single", "Một đoạn hay nhất", _MAKE,
    (_DURATION(45), *_make_opts(segments=False), *AUDIO_OPTIONS, *TRANS_OPTIONS),
    "autoclip_vn.concepts.chorus", description="Cắt một đoạn điệp khúc/cao trào, hook card, lời bài hát."))
register(Concept(
    "notcao", "Đo nốt cao",
    (*_INGEST, "5_tach_giong", "6_do_cao_do", "7_chon_doan", "7b_do_lai_chinh_xac", "8_cat_canh_tim_mat", "9_llm",
     "10_ve_panel", "translate_subs", "voiceover", "11_render", "audio_final", "12_qa_bia"),
    (_DURATION(32), O("pre_roll", "Dẫn trước nốt cao (giây)", "num", 22, 5, 60), _BRAND, *AUDIO_OPTIONS, *TRANS_OPTIONS),
    "autoclip_vn.concepts.notcao",
    description="Video nửa trên + đồ thị cao độ trực tiếp nửa dưới, khoe nốt cao nhất."))
register(Concept(
    "analyze", "Phân tích", _INGEST, (_DURATION(30),), "autoclip_vn.concepts.analyze",
    description="Tải nguồn, phân tích nhạc, không dựng video."))
register(Concept(
    "compare", "So sánh hai giọng",
    (*_INGEST, "5_tach_giong", "6_do_cao_do", "7_can_hai_ban", "8_chon_doan", "9_ve_panel", "10_do_hoa_sub",
     "voiceover", "11_render", "audio_final", "12_qa_bia"),
    (_DURATION(30), O("pre_roll", "Dẫn trước nốt cao (giây)", "num", 20, 5, 60),
     O("source_b", "Nguồn thứ hai (bản so sánh)", "str", None, hi=2000,
       help="Link, ytsearch1:… hoặc đường dẫn file; phải khác nguồn thứ nhất"), *AUDIO_OPTIONS),
    "autoclip_vn.concepts.compare", needs_second_source=True,
    description="Cùng một bài, hai giọng: hai đường cao độ chồng trên một trục, nốt cao nhất của từng người."))
register(Concept(
    "toppeaks", "Top cao trào",
    (*_INGEST, "5_tach_giong", "6_do_cao_do", "7_xep_hang_dinh", "8_cat_canh_tim_mat", "9_dung_doan",
     "10_ghep_dem_nguoc", "voiceover", "audio_final", "11_qa_bia"),
    (O("count", "Số đỉnh", "int", 3, 3, 5),
     O("clip_seconds", "Độ dài mỗi đoạn (giây)", "num", 8, 4, 15),
     O("min_gap", "Khoảng cách tối thiểu giữa hai đỉnh (giây)", "num", 12, 4, 60,
       help="Hai nốt cao gần nhau hơn mức này chỉ giữ nốt cao hơn"), *AUDIO_OPTIONS),
    "autoclip_vn.concepts.toppeaks",
    description="Các nốt cao nhất của bài, ghép đếm ngược #3 → #1."))
register(Concept(
    "lyricvideo", "Lyric video",
    (*_INGEST, "5_chon_doan", "6_loi_bai_hat", "7_nen_dong", "8_do_hoa_sub", "voiceover", "9_render",
     "audio_final", "10_qa_bia"),
    (_DURATION(45),
     O("start", "Điểm bắt đầu (giây)", "num", None, 0, 86400, help="Để trống = tự chọn điệp khúc"),
     O("palette", "Bảng màu nền", "enum", "auto", choices=("auto", "tim", "xanh", "cam", "luc"),
       help="auto = tự chọn theo tên bài"),
     O("lyrics", "Lời bài hát", "bool", True),
     O("whisper_model", "Model nhận lời", "enum", None, choices=_WHISPER, help="Để trống = theo Cài đặt"),
     *AUDIO_OPTIONS),
    "autoclip_vn.concepts.lyricvideo",
    description="Nền động đập theo nhịp + lời chạy karaoke từng từ trên âm thanh gốc của điệp khúc."))
register(Concept(
    kind="viral_clips",
    title="Cắt nhiều clip viral (1→N)",
    stages=("1_nap_nguon", "2_lay_loi_thoai", "3_chon_viral_clips"),
    options=(
        O("max_clips", "Số clip tối đa", "int", 5, 1, 15),
        O("min_clip_s", "Độ dài tối thiểu (giây)", "num", 20, 5, 90),
        O("max_clip_s", "Độ dài tối đa (giây)", "num", 60, 15, 120),
        O("min_score", "Điểm viral tối thiểu", "num", 6.5, 0, 10),
        O("review_before_render", "Duyệt trước khi render", "bool", False,
          help="Bật = chỉ lưu danh sách ứng viên để duyệt; tắt = tự động tạo các job render"),
        O("style", "Kiểu phụ đề", "enum", "modern", choices=CAPTION_STYLES),
        O("brand_kit_id", "Brand Kit ID", "str", None, hi=64),
        O("multi_layout", "Bố cục nhiều người", "enum", "auto", choices=("auto", "split", "stack", "follow")),
        O("aspect", "Tỉ lệ khung hình", "enum", "9:16", choices=RATIOS),
        O("custom_srt", "Phụ đề riêng (.srt/.vtt)", "str", None, hi=500),
        _BRAND,
        O("tagline", "Dòng nhỏ dưới tên kênh", "str", None, hi=120),
    ),
    module="autoclip_vn.concepts.viral_clips",
    aliases=("viral", "podcast", "highlights"),
    description="Tự động tìm & cắt nhiều đoạn viral từ video dài / podcast (LLM + Heatmap/RMS).",
))
