"""Dọn kho artifact (LRU) và di trú dữ liệu cũ. Không phụ thuộc studio app (chỉ import db khi cần).

Nguyên tắc an toàn: thiếu thông tin về job/lease thì KHÔNG xoá (fail closed).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .sched import _pid_alive
from .store import Store, import_legacy, source_fingerprint

RECENT_S = 30 * 60  # artifact vừa chạm (ghi hoặc cache hit) trong 30 phút: không bao giờ xoá
TMP_AGE_S = 3600  # thư mục/file dở dang quá 1 giờ thì được thu dọn bất kể ngân sách
DAY_S = 86400


class GcError(RuntimeError):
    """Không đủ thông tin an toàn để dọn (vd. đọc DB job/lease lỗi)."""


@dataclass
class Active:
    busy: set[str] = field(default_factory=set)  # fp của job running/queued
    leased: set[str] = field(default_factory=set)  # fp của job đang giữ lease
    outs: set[Path] = field(default_factory=set)  # out_dir của job running/queued
    unknown: str = ""  # lý do không xác định được fp của job đang chạy/giữ lease ('' = ổn)


class Plan(list):
    """list[Path] nhớ gốc + hàm kiểm lại bảo vệ để `apply` chống TOCTOU và xoá ngoài kho."""

    store_root: Path | None = None
    out_root: Path | None = None
    notes: list  # thông báo không chặn (vd. ngân sách không đạt được)
    reason: str = ""  # vì sao kế hoạch rỗng (fail closed)
    tmps: frozenset = frozenset()
    guard: Callable[[Path], str | None] | None = None
    conn: sqlite3.Connection | None = None
    use_db: bool = True

    def __init__(self, *a):
        super().__init__(*a)
        self.notes = []


# ---------- đo dung lượng (hardlink-aware, không theo symlink) ----------
def _inodes(p: Path, skip: frozenset[str] = frozenset()) -> dict[tuple[int, int], tuple[int, int, int]]:
    """{(dev,ino): (size, nlink, số link nằm trong p)} cho file thường dưới p."""
    out: dict[tuple[int, int], list[int]] = {}
    ap = os.path.abspath(p)
    if ap in skip or os.path.islink(p):
        return {}

    def add(path: str) -> None:
        if skip and os.path.abspath(path) in skip:
            return
        try:
            st = os.lstat(path)
        except OSError:
            return
        if not stat.S_ISREG(st.st_mode):
            return
        k = (st.st_dev, st.st_ino)
        if k in out:
            out[k][2] += 1
        else:
            out[k] = [st.st_size, st.st_nlink, 1]

    if not os.path.isdir(p):
        add(str(p))
    else:
        for dp, dns, fns in os.walk(p, followlinks=False):
            if skip:
                dns[:] = [d for d in dns if os.path.abspath(os.path.join(dp, d)) not in skip]
            for n in fns:
                add(os.path.join(dp, n))
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def _freeable(p: Path) -> int:
    return sum(sz for sz, nl, here in _inodes(p).values() if nl <= here)


def _max_mtime(p: Path) -> float:
    try:
        m = p.lstat().st_mtime
    except OSError:
        return 0.0
    if os.path.isdir(p) and not os.path.islink(p):
        for dp, dns, fns in os.walk(p, followlinks=False):
            for n in fns + dns:
                try:
                    m = max(m, os.lstat(os.path.join(dp, n)).st_mtime)
                except OSError:
                    pass
    return m


def _last_use(p: Path, marker: str) -> float:
    """Khoá LRU: mtime của manifest.json/video.mp4 (store bump mỗi lần cache hit); không dùng atime."""
    try:
        if not os.path.islink(p):
            mk = p / marker
            if mk.is_file():
                return mk.stat().st_mtime
        return p.lstat().st_mtime
    except OSError:
        return 0.0


def _same_or_inside(p: Path, q: Path) -> bool:
    return p == q or q in p.parents


# ---------- liệt kê ----------
def _units(store_root: Path) -> list[tuple[Path, str]]:
    """(thư mục artifact, fp). Artifact = <fp>/<stage>/<key>; riêng <fp>/legacy là một đơn vị."""
    out: list[tuple[Path, str]] = []
    if not store_root.is_dir():
        return out
    for fp in sorted(store_root.iterdir()):
        if fp.name.startswith(".") or fp.is_symlink() or not fp.is_dir():
            continue
        for stage in sorted(fp.iterdir()):
            if stage.name.startswith("."):
                continue
            if stage.is_symlink() or stage.name == "legacy":
                out.append((stage, fp.name))
            elif stage.is_dir():
                for key in sorted(stage.iterdir()):
                    if not key.name.startswith("."):
                        out.append((key, fp.name))
    return out


def _is_tmp(name: str, is_dir: bool) -> bool:
    return name.startswith(".tmp-") if is_dir else (name.startswith(".") and ".part" in name)


def _tmps(store_root: Path) -> list[Path]:
    """Chỉ tên tạm ở cấp trực tiếp trong stage/key chưa commit (không manifest) hoặc fp/legacy; không động vào artifact đã commit."""
    found: list[Path] = []

    def scan(d: Path) -> None:
        try:
            for c in d.iterdir():
                if not c.is_symlink() and _is_tmp(c.name, c.is_dir()):
                    found.append(c)
        except OSError:
            pass

    for fp in (store_root.iterdir() if store_root.is_dir() else []):
        if fp.name.startswith(".") or fp.is_symlink() or not fp.is_dir():
            continue
        for stage in fp.iterdir():
            if stage.is_symlink() or not stage.is_dir() or stage.name.startswith("."):
                continue
            if stage.name == "legacy":
                scan(stage)
                continue
            scan(stage)
            for key in stage.iterdir():
                if key.is_dir() and not key.is_symlink() and not key.name.startswith(".") \
                        and not (key / "manifest.json").exists():
                    scan(key)
    return found


def _fp_of(path: Path, store_root: Path) -> str:
    try:
        return path.relative_to(store_root).parts[0]
    except (ValueError, IndexError):
        return ""


# ---------- job/lease đang hoạt động ----------
def _local_fp(source: str) -> str | None:
    try:
        p = Path(source)
        if source and p.is_file():
            return source_fingerprint(p)
    except (OSError, ValueError):
        pass
    return None


def _result_fp(raw: str | None) -> str | None:
    try:
        d = json.loads(raw) if raw else None
    except ValueError:
        return None
    return d.get("fp") if isinstance(d, dict) and isinstance(d.get("fp"), str) else None


def _job_fps(source, result, fp) -> set[str] | None:
    """Mọi vân tay nguồn của job (jobs.fp có thể là danh sách ngăn cách bằng dấu phẩy: job nhiều nguồn).
    None = không xác định hoặc danh sách hỏng (có phần tử rỗng/khoảng trắng) -> gọi bên ngoài fail closed."""
    if fp:
        parts = str(fp).split(",")
        if any(not x or x != x.strip() for x in parts):
            return None
        return set(parts)
    one = _result_fp(result) or _local_fp(source or "")
    return {one} if one else None


def active_from_conn(c: sqlite3.Connection) -> Active:
    """Job running/queued + lease từ DB. fp lấy từ jobs.fp (đặt khi ingest xong), rồi result.fp, rồi file nguồn cục bộ.

    Job running (hoặc job giữ lease) không rõ fp -> `unknown` (kế hoạch fail closed). Job queued không rõ fp: bỏ qua.
    """
    a = Active()
    cols = {r[1] for r in c.execute("PRAGMA table_info(jobs)")}
    fpcol = "fp" if "fp" in cols else "NULL"
    for jid, src, status, out_dir, result, fp in c.execute(
            f"SELECT id,source,status,out_dir,result,{fpcol} FROM jobs WHERE status IN ('running','queued')"):
        f = _job_fps(src, result, fp)
        if f:
            a.busy |= f
        elif status == "running":
            a.unknown = f"job #{jid} đang chạy nhưng chưa biết vân tay nguồn"
        if out_dir:
            a.outs.add(Path(os.path.abspath(out_dir)))
    lcols = {r[1] for r in c.execute("PRAGMA table_info(leases)")}
    stcol = "l.start_time" if "start_time" in lcols else "0"
    for lid, pid, start_time, jid, jrow, src, result, fp in c.execute(
            f"SELECT l.id,l.pid,{stcol},l.job_id,j.id,j.source,j.result,j.{fpcol} FROM leases l LEFT JOIN jobs j ON j.id=l.job_id"):
        if not _pid_alive(pid, start_time or 0):
            continue
        if jrow is None:  # job_id NULL (CLI `make`) hoặc job đã bị xoá: không biết artifact nào đang dùng
            a.unknown = "lease không gắn job (CLI?) đang giữ tài nguyên" + (f" (job #{jid} không còn)" if jid else "")
            continue
        f = _job_fps(src, result, fp)
        if f:
            a.leased |= f
        else:
            a.unknown = f"lease của job #{jid} chưa biết vân tay nguồn"
    return a


# ---------- kế hoạch ----------
def plan(store_root: Path, out_root: Path, max_gb: float, max_days: int, *, protect: set[Path] | None = None,
         now: float | None = None, include_outputs: bool = False, use_db: bool = True,
         conn: sqlite3.Connection | None = None, busy_fps: set[str] | None = None,
         leased_fps: set[str] | None = None, busy_out: set[Path] | None = None) -> Plan:
    """Đường dẫn cần xoá, truy cập-cũ-nhất trước, tới khi ≤ max_gb và không còn gì quá max_days (0 = không giới hạn).

    Mặc định chỉ dọn artifact trong kho; thư mục kết quả `out_root/<name>` (có video.mp4) chỉ khi include_outputs.
    Trạng thái job/lease lấy từ `conn` (hoặc studio.db); lỗi -> GcError. use_db=False (CLI --no-db): chỉ thu dọn
    file tạm và artifact cũ hơn max(max_days, 1 ngày). busy_fps/leased_fps/busy_out: tiêm trực tiếp (cho test).
    """
    if include_outputs and not use_db:
        raise ValueError("include_outputs không dùng được khi use_db=False (không biết job nào đang ghi kết quả)")
    store_root, out_root = Path(store_root), Path(out_root)
    now = time.time() if now is None else now
    inject = any(x is not None for x in (busy_fps, leased_fps, busy_out))
    prot = {Path(os.path.abspath(p)) for p in (protect or set())}

    def load_active() -> Active:
        if inject:
            return Active(set(busy_fps or ()), set(leased_fps or ()), {Path(os.path.abspath(p)) for p in busy_out or ()})
        if not use_db:
            return Active()
        try:
            if conn is not None:
                return active_from_conn(conn)
            from .studio import db

            return active_from_conn(db.conn())
        except Exception as e:  # noqa: BLE001
            raise GcError(f"không đọc được DB job/lease, không dọn để an toàn: {e}") from e

    def blocked(act: Active, p: Path, fp: str, tmp: bool) -> str | None:
        ap = Path(os.path.abspath(p))
        if fp and (fp in act.busy or fp in act.leased):
            return "thuộc job đang chạy/giữ lease"
        for q in prot | act.outs:
            if _same_or_inside(ap, q) or _same_or_inside(q, ap):
                return "được bảo vệ"
        if not tmp and now - _max_mtime(p) < RECENT_S:
            return "vừa dùng trong 30 phút"
        if tmp and now - _max_mtime(p) < TMP_AGE_S:
            return "file tạm còn mới"
        return None

    def guard(p: Path) -> str | None:
        try:
            act = load_active()
        except GcError as e:
            return str(e)
        if act.unknown:
            return act.unknown
        ap = Path(os.path.abspath(p))
        in_store = _under(ap, store_root)
        return blocked(act, ap, _fp_of(ap, Path(os.path.abspath(store_root))) if in_store else "", ap in result.tmps)

    result = Plan()
    result.store_root, result.out_root, result.guard, result.conn, result.use_db = store_root, out_root, guard, conn, use_db
    act = load_active()
    if act.unknown:
        result.reason = act.unknown
        return result

    tmps = [t for t in _tmps(store_root) if blocked(act, t, _fp_of(t, store_root), True) is None]
    result.tmps = frozenset(Path(os.path.abspath(t)) for t in tmps)
    tmp_skip = frozenset(os.path.abspath(t) for t in tmps)

    units: list[tuple[Path, str, str]] = [(p, fp, "manifest.json") for p, fp in _units(store_root)]
    if include_outputs and out_root.is_dir():
        for p in sorted(out_root.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_symlink() or (p.is_dir() and (p / "video.mp4").is_file()):
                units.append((p, "", "video.mp4"))

    total_ino: dict[tuple[int, int], tuple[int, int]] = {}
    cands: list[tuple[float, Path, dict]] = []
    for p, fp, marker in units:
        ino = _inodes(p, skip=tmp_skip)
        for k, (sz, nl, _h) in ino.items():
            total_ino[k] = (sz, nl)
        if blocked(act, p, fp, False) is None:
            cands.append((_last_use(p, marker), p, ino))

    tmp_inos = [_inodes(t) for t in tmps]
    for ino in tmp_inos:
        for k, (sz, nl, _h) in ino.items():
            total_ino[k] = (sz, nl)

    remaining = {k: nl for k, (_sz, nl) in total_ino.items()}
    total = sum(sz for sz, _ in total_ino.values())

    def release(ino: dict) -> int:
        freed = 0
        for k, (sz, _nl, here) in ino.items():
            if remaining[k] <= 0:
                continue
            remaining[k] -= here
            if remaining[k] <= 0:
                freed += sz
        return freed

    for ino in tmp_inos:
        total -= release(ino)

    budget = int(max_gb * (1 << 30)) if max_gb and max_gb > 0 else None
    limit_s = max_days * DAY_S if max_days and max_days > 0 else None
    if not use_db and not inject:  # chế độ không DB: chỉ dựa vào tuổi, tối thiểu 1 ngày
        budget, limit_s = None, max(max_days, 1) * DAY_S
    if budget is not None:  # phần không thể giải phóng (hardlink ra ngoài, mục được bảo vệ) đã vượt ngân sách?
        rem = dict(remaining)
        freed_all = 0
        for _acc, _p, ino in cands:
            for k, (sz, _nl, here) in ino.items():
                if rem[k] <= 0:
                    continue
                rem[k] -= here
                if rem[k] <= 0:
                    freed_all += sz
        floor = total - freed_all
        if floor >= budget:
            result.notes.append(f"ngân sách không đạt được: {floor / (1 << 30):.2f} GB không thể giải phóng")
            budget = None
    chosen: list[Path] = []
    if budget is not None or limit_s is not None:
        for acc, p, ino in sorted(cands, key=lambda t: (t[0], str(t[1]))):
            too_old = limit_s is not None and now - acc > limit_s
            over = budget is not None and total > budget
            if not (too_old or over):
                continue
            if not too_old:  # chỉ vì ngân sách: bỏ qua mục không giải phóng được gì (hardlink ra ngoài)
                trial = sum(sz for k, (sz, _nl, here) in ino.items() if remaining[k] > 0 and remaining[k] - here <= 0)
                if trial == 0:
                    continue
            chosen.append(p)
            total -= release(ino)
    result.extend([t for t in tmps if not any(_same_or_inside(t, c) for c in chosen)] + chosen)
    return result


def _under(p: Path, root: Path) -> bool:
    ap, ar = os.path.abspath(p), os.path.abspath(root)
    return ap != ar and os.path.commonpath([ap, ar]) == ar


def _clean_chain(p: Path, root: Path) -> bool:
    """Chuỗi cha của p (tới root) không đi qua symlink: realpath(parent) == root_real/phần tương đối."""
    ap, ar = os.path.abspath(p), os.path.abspath(root)
    parent = os.path.dirname(ap)
    expect = os.path.join(os.path.realpath(ar), os.path.relpath(parent, ar)) if parent != ar else os.path.realpath(ar)
    return os.path.realpath(parent) == os.path.normpath(expect)


def apply(plan: list[Path], *, store_root: Path | None = None, out_root: Path | None = None,
          conn: sqlite3.Connection | None = None) -> dict:
    """Xoá các đường dẫn trong kế hoạch.

    ValueError (chưa xoá gì) nếu có đường dẫn ngoài hai gốc hoặc đi qua symlink tổ tiên. Trước khi xoá từng mục kiểm lại
    bảo vệ (lease/job mới xuất hiện, vừa dùng): mục bị bảo vệ vào `skipped`. Xoá thư mục kết quả -> xoá out_dir của job
    `done` tương ứng trong DB (`reconciled`).
    """
    store_root = Path(store_root) if store_root else getattr(plan, "store_root", None)
    out_root = Path(out_root) if out_root else getattr(plan, "out_root", None)
    roots = [r for r in (store_root, out_root) if r]
    if not roots:
        raise ValueError("apply cần store_root/out_root để kiểm tra đường dẫn")
    guard = getattr(plan, "guard", None)
    for p in plan:
        hit = [r for r in roots if _under(p, r)]
        if not hit:
            raise ValueError(f"từ chối xoá đường dẫn ngoài kho/kết quả: {p}")
        if not _clean_chain(p, hit[0]):
            raise ValueError(f"từ chối xoá: đường dẫn đi qua symlink: {p}")
    res: dict = {"deleted": 0, "freed_bytes": 0, "errors": [], "skipped": [], "reconciled": []}
    gone_out: list[Path] = []
    for p in map(Path, plan):
        p = Path(os.path.abspath(p))
        try:
            if not os.path.lexists(p):
                continue
            why = guard(p) if guard else None
            if why:
                res["skipped"].append(f"{p}: skipped: now protected ({why})")
                continue
            sz = _freeable(p)
            if os.path.islink(p) or not os.path.isdir(p):
                p.unlink()
            else:
                shutil.rmtree(p)
            res["deleted"] += 1
            res["freed_bytes"] += sz
            if store_root and _under(p, store_root):
                _prune_parents(p.parent, Path(os.path.abspath(store_root)))
            elif out_root and _under(p, out_root):
                gone_out.append(p)
        except OSError as e:
            res["errors"].append(f"{p}: {e}")
    if gone_out:
        try:
            c = conn or getattr(plan, "conn", None)
            if c is None:
                from .studio import db

                c = db.conn()
            res["reconciled"] = _reconcile_outputs(c, gone_out)
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"không cập nhật được DB job: {e}")
    return res


def _reconcile_outputs(c: sqlite3.Connection, gone: list[Path]) -> list[int]:
    gone_s = {os.path.abspath(g) for g in gone}
    ids = [jid for jid, od in c.execute("SELECT id,out_dir FROM jobs WHERE status='done' AND out_dir<>''")
           if os.path.abspath(od) in gone_s]
    for jid in ids:
        c.execute("UPDATE jobs SET out_dir='' WHERE id=?", (jid,))
    _purge_drafts(c, gone)
    c.commit()
    return ids


def _purge_drafts(c: sqlite3.Connection, gone: list[Path]) -> None:
    """Thư mục kết quả đã xoá -> bỏ lịch sử/bản nháp của nó (dựng lại cùng tên không thừa hưởng)."""
    have = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    roots = [os.path.realpath(g) for g in gone]
    for table in ("edit_head", "edit_log", "drafts"):
        if table not in have:
            continue
        projects = [r[0] for r in c.execute(f"SELECT DISTINCT project FROM {table}")]
        for p in projects:
            if any(p == g or p.startswith(g + os.sep) for g in roots):
                c.execute(f"DELETE FROM {table} WHERE project=?", (p,))


def _prune_parents(d: Path, root: Path) -> None:
    while d != root and root in d.parents:
        try:
            locks = d / ".locks"
            if locks.is_dir() and [x.name for x in d.iterdir()] == [".locks"]:
                shutil.rmtree(locks, ignore_errors=True)
            d.rmdir()
        except OSError:
            return
        d = d.parent


def migrate(work_root: Path, c: sqlite3.Connection) -> dict:
    """Nhập cache cũ work/<id>/ vào work/.store và gắn `runs` cho job đã xong chưa có runs. Idempotent."""
    work_root = Path(work_root)
    store = Store(work_root / ".store")
    dirs = files = 0
    if work_root.is_dir():
        for d in sorted(work_root.iterdir()):
            if d.name.startswith(".") or not d.is_dir():
                continue
            n = import_legacy(d, store)
            if any(d.glob("source.*")):
                dirs += 1
            files += n
    jobs = runs = 0
    rows = c.execute("SELECT id,result,started,finished FROM jobs WHERE status='done' AND NOT EXISTS "
                     "(SELECT 1 FROM runs WHERE runs.job_id=jobs.id)").fetchall()
    for jid, result, started, finished in rows:
        try:
            timings = (json.loads(result) if result else {}).get("timings")
        except (ValueError, AttributeError):
            timings = None
        if not isinstance(timings, dict) or not timings:
            continue
        t = started or finished or time.time()
        for stage, sec in timings.items():
            try:
                sec = float(sec)
            except (TypeError, ValueError):
                continue
            c.execute("INSERT INTO runs(job_id,stage,status,cached,started,finished,seconds) VALUES(?,?,?,?,?,?,?)",
                      (jid, str(stage), "done", 0, t, t + sec, sec))
            t += sec
            runs += 1
        jobs += 1
    c.commit()
    return {"legacy_dirs": dirs, "files": files, "jobs": jobs, "runs": runs}
