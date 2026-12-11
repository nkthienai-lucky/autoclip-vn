"""Hàng đợi: lấy job từ DB, chạy tiến trình con, đọc tiến độ từ stdout."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import traceback

from .. import platform_compat, settings, webhooks
from ..config import ROOT
from ..integrations import integration_manager
from ..publish import store as pub_store
from ..sched import LeaseClient
from . import db


def _enqueue_job_event(conn: sqlite3.Connection, job_id: int, event_name: str, now: float) -> None:
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (int(job_id),)).fetchone()
    if row is None:
        return
    job_dict = db._row(row)
    if job_dict is not None:
        webhooks.enqueue_event(event_name, webhooks.build_job_data(job_dict), conn=conn, now=now)


def auto_max_jobs() -> int:
    """Số job song song tự động: có GPU -> min(4, nhân//4); không GPU -> min(2, nhân//8); tối thiểu 1."""
    from .. import config

    cores = os.cpu_count() or 1
    try:
        gpu = config.torch_device() == "cuda"
    except Exception:  # noqa: BLE001
        gpu = False
    return max(1, min(4, cores // 4) if gpu else min(2, cores // 8))


def max_jobs() -> int:
    try:
        n = int(settings.load()["max_jobs"])
    except (TypeError, ValueError, KeyError):
        return 1
    return auto_max_jobs() if n <= 0 else min(8, n)


class Worker:
    def __init__(self) -> None:
        self.procs: dict[int, subprocess.Popen] = {}
        self.canceled: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lockfd = None
        self._wh_executor: ThreadPoolExecutor | None = None
        self._wh_inflight: set[Future[object]] = set()
        self._lease_client: LeaseClient | None = None
        # Guards _lease_client: the background loop and API threads may call
        # _leases() at the same time; without it each could build its own
        # LeaseClient and the loser's SQLite connection would never be closed.
        self._lease_lock = threading.Lock()

    def _leases(self) -> LeaseClient:
        db_path = settings.DATA / "studio.db"
        with self._lease_lock:
            if self._lease_client is None or self._lease_client.db_path != db_path:
                if self._lease_client is not None:
                    self._lease_client.close()
                self._lease_client = LeaseClient(db_path)
            return self._lease_client

    def _acquire_instance_lock(self) -> None:
        """Chỉ một server dùng một thư mục dữ liệu (tránh reset_orphans giết job của server kia)."""
        settings.DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = open(settings.DATA / "server.lock", "a+")
        try:
            platform_compat.acquire_file_lock(fd, nonblocking=True, shared=False)
        except OSError as e:
            fd.close()
            raise RuntimeError(f"Đã có server khác đang dùng thư mục dữ liệu {settings.DATA}") from e
        self._lockfd = fd

    def start(self) -> None:
        self._acquire_instance_lock()
        integration_manager.start()
        try:
            self._stop.clear()
            db.reset_orphans()
            webhooks.reset_stale_delivering()
            webhooks.clear_stale_in_progress()
            now = time.time()
            with db.transaction() as conn:
                for post in pub_store.recover_stale_publishing(conn=conn):
                    webhooks.enqueue_event(
                        "post.failed",
                        webhooks.build_post_data(post),
                        conn=conn,
                        now=now,
                    )
            integration_manager.notify_outbox()
            self._wh_inflight = set()
            self._wh_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wh-dispatch")
            self._thread = threading.Thread(target=self._loop, daemon=True, name="job-worker")
            self._thread.start()
        except BaseException:
            integration_manager.stop()
            if self._lockfd:
                try:
                    platform_compat.release_file_lock(self._lockfd)
                    self._lockfd.close()
                finally:
                    self._lockfd = None
            raise

    def stop(self) -> None:
        self._stop.set()
        integration_manager.stop()
        for jid in list(self.procs):
            self.cancel(jid)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._wh_executor is not None:
            self._wh_executor.shutdown(wait=False, cancel_futures=True)
            self._wh_executor = None
        self._wh_inflight.clear()
        if self._lockfd:
            try:
                platform_compat.release_file_lock(self._lockfd)
                self._lockfd.close()
            finally:
                self._lockfd = None
        with self._lease_lock:
            if self._lease_client is not None:
                try:
                    self._lease_client.close()
                finally:
                    self._lease_client = None

    def cancel(self, job_id: int) -> bool:
        p = self.procs.get(job_id)
        if p and p.poll() is None:
            self.canceled.add(job_id)
            platform_compat.terminate_process_tree(p, force=False)
            return True
        job = db.get(job_id)
        if job and job["status"] == "queued":
            # Chỉ huỷ nếu vẫn còn queued (worker có thể vừa nhận job này).
            now = time.time()
            canceled_ok = False
            with db.transaction() as c:
                cur = c.execute(
                    "UPDATE jobs SET status='canceled', finished=? WHERE id=? AND status='queued'",
                    (now, job_id),
                )
                if cur.rowcount == 1:
                    canceled_ok = True
                    _enqueue_job_event(c, job_id, "job.canceled", now)
            if canceled_ok:
                integration_manager.notify_outbox()
                return True
            return self.cancel(job_id) if job_id in self.procs else False
        return False

    def _reap_wh_inflight(self) -> None:
        done_futs = {f for f in self._wh_inflight if f.done()}
        for fut in done_futs:
            self._wh_inflight.discard(fut)
            try:
                fut.result()
            except Exception:  # noqa: BLE001
                traceback.print_exc()

    def _loop(self) -> None:
        last_reap = time.monotonic() - 5.0
        last_prune = time.monotonic() - 3600.0
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now - last_reap >= 5.0:
                    last_reap = now
                    self._leases().reap()
                if now - last_prune >= 3600.0:
                    last_prune = now
                    webhooks.prune_old()

                self._reap_wh_inflight()
                wh_slots = max(0, 2 - len(self._wh_inflight))
                if wh_slots > 0 and self._wh_executor is not None and not self._stop.is_set():
                    for delivery in webhooks.claim_due(limit=wh_slots):
                        fut = self._wh_executor.submit(webhooks.send_delivery, delivery)
                        self._wh_inflight.add(fut)

                free = max_jobs() - len(self.procs)
                if free > 0:
                    for job in db.queued(free + 8):
                        if free <= 0:
                            break
                        # Không chạy hai job trên cùng một thư mục kết quả (rerender/export/xoá chồng nhau).
                        if job["out_dir"] and db.out_dir_busy(job["out_dir"], exclude=job["id"]):
                            continue
                        if self._launch(job):
                            free -= 1
            except Exception:  # noqa: BLE001  vòng lặp không được chết vì một lỗi
                traceback.print_exc()
            self._stop.wait(1.0)

    def _launch(self, job: dict) -> bool:
        jid = job["id"]
        if not db.claim(jid):  # đã bị huỷ giữa chừng
            return False
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        cfg = settings.load()
        try:
            threads = int(cfg["cpu_threads"])
        except (TypeError, ValueError):
            threads = 0
        if threads > 0:
            env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                       AUTOCLIP_CPU_THREADS=str(threads))
        else:
            mj = max_jobs()
            if mj > 1:
                cap = str(max(1, ((os.cpu_count() or 2) - 1) // mj))
                env.update(OMP_NUM_THREADS=cap, MKL_NUM_THREADS=cap, OPENBLAS_NUM_THREADS=cap)
        if cfg["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""  # ép CPU toàn bộ (Whisper, Demucs, CREPE, NVENC)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "autoclip_vn.studio.runner", str(jid)],
                cwd=ROOT if ROOT.is_dir() else None,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **platform_compat.subprocess_new_group_kwargs(),
            )
        except OSError as e:
            now = time.time()
            err_msg = webhooks.redact_all(f"Không chạy được tiến trình: {e}")
            with db.transaction() as c:
                c.execute(
                    "UPDATE jobs SET status='failed', error=?, finished=? WHERE id=?",
                    (err_msg, now, jid),
                )
                _enqueue_job_event(c, jid, "job.failed", now)
            integration_manager.notify_outbox()
            return False
        self.procs[jid] = proc
        db.update(jid, pid=proc.pid)
        threading.Thread(target=self._pump, args=(job, proc), daemon=True, name=f"job-{jid}").start()
        return True

    def _pump(self, job: dict, proc: subprocess.Popen) -> None:
        jid = job["id"]
        marks, result, error, last_stat = 0, None, "", 0.0
        try:
            with open(db.log_path(jid), "w", encoding="utf-8") as log:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    try:
                        if line.startswith("@@STAGE "):
                            st = json.loads(line[8:])
                            progress = min(0.97, float(st["progress"]))
                            if st.get("status", "done") != "start":
                                marks += 1
                                log.write(f"[stage] {st['name']} {st['sec']}s\n")
                            db.update(jid, stage=st["name"], marks=marks, progress=progress)
                            continue
                        if line.startswith("@@RESULT "):
                            result = json.loads(line[9:])
                            continue
                        if line.startswith("@@ERROR "):
                            error = str(json.loads(line[8:]))
                            continue
                    except (ValueError, KeyError, TypeError):
                        log.write("[bỏ qua dòng tiến độ hỏng] " + line[:200] + "\n")
                        continue
                    if line.startswith("frame=") or "\r" in line:
                        if time.time() - last_stat > 2:  # ffmpeg -stats rất dày, chỉ ghi thưa
                            log.write(line[-120:] + "\n")
                            last_stat = time.time()
                    else:
                        log.write(line + "\n")
                    log.flush()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            platform_compat.terminate_process_tree(proc, force=False)
            error = error or "Lỗi nội bộ khi đọc tiến trình"
        finally:
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                platform_compat.terminate_process_tree(proc, force=True)
                code = proc.wait()
            self.procs.pop(jid, None)
            try:
                self._leases().reap()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            try:
                now = time.time()
                if jid in self.canceled:
                    self.canceled.discard(jid)
                    event_name = "job.canceled"
                    fields: dict[str, object] = {"status": "canceled", "finished": now, "error": "Đã huỷ"}
                elif code == 0 and result is not None:
                    event_name = "job.done"
                    fields = {
                        "status": "done",
                        "progress": 1.0,
                        "stage": "xong",
                        "result": json.dumps(result, ensure_ascii=False),
                        "title": result.get("title", ""),
                        "out_dir": result.get("out_dir") or job["out_dir"],
                        "finished": now,
                    }
                else:
                    event_name = "job.failed"
                    err_txt = webhooks.redact_all(error or f"Tiến trình thoát với mã {code}")
                    fields = {"status": "failed", "error": err_txt, "finished": now}

                with db.transaction() as c:
                    sets = ",".join(f"{k}=?" for k in fields)
                    c.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), jid))
                    _enqueue_job_event(c, jid, event_name, now)
                integration_manager.notify_outbox()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
