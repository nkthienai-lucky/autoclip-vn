from __future__ import annotations

from .models import Word


def join_words(words: list[Word]) -> str:
    return " ".join(w.w for w in words).strip()


def group_lines(words: list[Word], max_words: int = 4, max_chars: int = 22, max_gap: float = 0.8) -> list[list[Word]]:
    """Gom từ thành dòng ngắn kiểu CapCut: ngắt khi đủ số từ/ký tự hoặc có khoảng lặng."""
    lines: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            chars = sum(len(x.w) + 1 for x in cur) + len(w.w)
            # Lời Việt viết hoa đầu câu hát -> không ghép lẫn 2 câu vào một dòng.
            new_sentence = w.w[:1].isupper() and not cur[-1].w.isupper()
            if len(cur) >= max_words or chars > max_chars or gap > max_gap or new_sentence:
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines
