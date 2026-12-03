"""Bản nháp server-side: lịch sử hoàn tác/làm lại + bản nháp đặt tên, khoá lạc quan `rev` (SQLite).

Mỗi snapshot là TOÀN BỘ tài liệu chỉnh sửa (`editing.plan_to_doc`) nên lịch sử sống qua các lần render, không phụ
thuộc plan.json hiện tại. `project` = đường dẫn tuyệt đối của out_dir. Người gọi kiểm nội dung state trước
(`validate.clean_state`); ở đây chỉ giới hạn kích thước. Mọi thao tác so `rev` rồi ghi trong một giao dịch
`BEGIN IMMEDIATE`, nên nhiều tab/tiến trình không ghi đè nhau.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import db

MAX_LOG = 100
MAX_STATE_BYTES = 262144
MAX_NAMED = 50
MAX_NAME_CHARS = 60


@dataclass
class DraftView:
    rev: int
    state: dict
    can_undo: bool
    can_redo: bool
    label: str


class Conflict(Exception):
    """`expect_rev` đã cũ (tab/tiến trình khác vừa ghi); `current` là trạng thái hiện tại."""

    def __init__(self, current: DraftView) -> None:
        super().__init__("Bản nháp đã đổi ở tab khác; hãy tải trạng thái mới rồi thử lại")
        self.current = current


class NothingToDo(Exception):
    """Hết lịch sử để hoàn tác/làm lại."""


def _encode(state: dict) -> str:
    try:
        text = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        size = len(text.encode("utf-8"))
    except (TypeError, ValueError) as e:  # NaN, ký tự surrogate lẻ, kiểu lạ
        raise ValueError("Trạng thái nháp chứa dữ liệu không lưu được") from e
    if size > MAX_STATE_BYTES:
        raise ValueError(f"Trạng thái nháp quá lớn ({size // 1024} KB, tối đa {MAX_STATE_BYTES // 1024} KB)")
    return text


def _head(c: sqlite3.Connection, project: str) -> tuple[int, int] | None:
    r = c.execute("SELECT rev,head FROM edit_head WHERE project=?", (project,)).fetchone()
    return (r["rev"], r["head"]) if r else None


def _view(c: sqlite3.Connection, project: str) -> DraftView:
    h = _head(c, project)
    if h is None:
        return DraftView(0, {}, False, False, "")
    rev, head = h
    row = c.execute("SELECT state,label FROM edit_log WHERE project=? AND seq=?", (project, head)).fetchone()
    lo, hi = c.execute("SELECT MIN(seq),MAX(seq) FROM edit_log WHERE project=?", (project,)).fetchone()
    return DraftView(rev, json.loads(row["state"]), lo < head, hi > head, row["label"] or "")


def _expect(c: sqlite3.Connection, project: str, expect_rev: int) -> tuple[int, int] | None:
    h = _head(c, project)
    if (h[0] if h else 0) != expect_rev:
        raise Conflict(_view(c, project))
    return h


def _init(c: sqlite3.Connection, project: str, text: str, rev: int, label: str) -> None:
    c.execute("INSERT INTO edit_log(project,seq,state,label,ts) VALUES(?,?,?,?,?)", (project, 0, text, label, time.time()))
    c.execute("INSERT INTO edit_head(project,rev,head) VALUES(?,?,?)", (project, rev, 0))


def get_view(project: str, base: Callable[[], dict]) -> DraftView:
    """Trạng thái hiện tại; chưa có lịch sử thì khởi tạo snapshot 0 (rev 0) từ `base()`."""
    with db.transaction() as c:
        if _head(c, project) is not None:
            return _view(c, project)
    text = _encode(base())  # đọc plan ngoài giao dịch ghi
    with db.transaction() as c:
        if _head(c, project) is None:  # tiến trình khác có thể vừa khởi tạo
            _init(c, project, text, 0, "")
        return _view(c, project)


def _push(c: sqlite3.Connection, project: str, state: dict, text: str, expect_rev: int, label: str) -> DraftView:
    h = _expect(c, project, expect_rev)
    if h is None:
        _init(c, project, text, 1, label)
        return _view(c, project)
    rev, head = h
    if _view(c, project).state == state:  # không đổi gì: không tăng rev, không cắt đuôi redo
        return _view(c, project)
    seq = head + 1
    c.execute("DELETE FROM edit_log WHERE project=? AND seq>?", (project, head))
    c.execute("INSERT INTO edit_log(project,seq,state,label,ts) VALUES(?,?,?,?,?)", (project, seq, text, label, time.time()))
    c.execute("DELETE FROM edit_log WHERE project=? AND seq<=?", (project, seq - MAX_LOG))
    c.execute("UPDATE edit_head SET rev=?,head=? WHERE project=?", (rev + 1, seq, project))
    return _view(c, project)


def push(project: str, state: dict, expect_rev: int, label: str = "") -> DraftView:
    text = _encode(state)
    with db.transaction() as c:
        return _push(c, project, state, text, expect_rev, label)


def _move(project: str, expect_rev: int, back: bool) -> DraftView:
    with db.transaction() as c:
        h = _expect(c, project, expect_rev)
        row = None
        if h is not None:
            q = ("SELECT MAX(seq) FROM edit_log WHERE project=? AND seq<?" if back
                 else "SELECT MIN(seq) FROM edit_log WHERE project=? AND seq>?")
            row = c.execute(q, (project, h[1])).fetchone()
        if row is None or row[0] is None:
            raise NothingToDo("Không còn gì để hoàn tác" if back else "Không còn gì để làm lại")
        c.execute("UPDATE edit_head SET rev=?,head=? WHERE project=?", (h[0] + 1, row[0], project))
        return _view(c, project)


def undo(project: str, expect_rev: int) -> DraftView:
    return _move(project, expect_rev, back=True)


def redo(project: str, expect_rev: int) -> DraftView:
    return _move(project, expect_rev, back=False)


# ---------- bản nháp đặt tên ----------
def clean_name(name) -> str:
    """Tên đã bỏ khoảng trắng hai đầu; cấm ký tự làm hỏng đường dẫn URL."""
    if not isinstance(name, str):
        raise ValueError(f"Tên bản nháp phải là chuỗi 1–{MAX_NAME_CHARS} ký tự")
    name = name.strip()
    if not 1 <= len(name) <= MAX_NAME_CHARS:
        raise ValueError(f"Tên bản nháp phải dài 1–{MAX_NAME_CHARS} ký tự")
    if name in (".", "..") or "/" in name or "\\" in name or not name.isprintable():
        raise ValueError("Tên bản nháp không được chứa / \\ hoặc ký tự điều khiển")
    return name


def save_named(project: str, name: str, state: dict) -> None:
    """Lưu (hoặc ghi đè) một bản đặt tên; không đụng lịch sử hoàn tác."""
    name, text = clean_name(name), _encode(state)
    with db.transaction() as c:
        others = c.execute("SELECT COUNT(*) FROM drafts WHERE project=? AND name!=?", (project, name)).fetchone()[0]
        if others >= MAX_NAMED:
            raise ValueError(f"Tối đa {MAX_NAMED} bản nháp mỗi dự án; hãy xoá bớt")
        c.execute("INSERT OR REPLACE INTO drafts(project,name,state,updated) VALUES(?,?,?,?)",
                  (project, name, text, time.time()))


def list_named(project: str) -> list[dict]:
    with db.transaction() as c:
        rows = c.execute("SELECT name,updated FROM drafts WHERE project=? ORDER BY updated DESC,name", (project,))
        return [dict(r) for r in rows.fetchall()]


def load_named(project: str, name: str, expect_rev: int) -> DraftView:
    """Đưa bản đặt tên lên đầu lịch sử như một snapshot mới (hoàn tác được)."""
    with db.transaction() as c:
        r = c.execute("SELECT state FROM drafts WHERE project=? AND name=?", (project, name.strip())).fetchone()
        if r is None:
            raise KeyError(name)
        return _push(c, project, json.loads(r["state"]), r["state"], expect_rev, f"Tải bản nháp: {name.strip()}")


def delete_named(project: str, name: str) -> None:
    with db.transaction() as c:
        if not c.execute("DELETE FROM drafts WHERE project=? AND name=?", (project, name.strip())).rowcount:
            raise KeyError(name)


def purge(project: str) -> None:
    """Bỏ toàn bộ lịch sử và bản nháp của dự án (khi thư mục kết quả bị xoá)."""
    with db.transaction() as c:
        for table in ("edit_head", "edit_log", "drafts"):
            c.execute(f"DELETE FROM {table} WHERE project=?", (project,))
