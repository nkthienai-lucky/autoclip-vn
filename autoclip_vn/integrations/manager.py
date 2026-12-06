"""Trình quản lý vòng đời luồng nền hợp nhất (lazy-start theo cấu hình, zero idle threads)."""

from __future__ import annotations

import threading
import time
from typing import Any

from .. import settings
from ..publish.secrets import get_integration_secret
from ..webhooks.security import redact_all, truncate_redacted
from . import outbox, scheduler, telegram_bot


class IntegrationManager:
    """Quản lý 3 luồng nền độc lập: telegram-poller, automation-outbox, automation-scheduler."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started = False
        self._stop_event = threading.Event()
        self._outbox_wake = threading.Event()

        self._tg_thread: threading.Thread | None = None
        self._tg_stop: threading.Event | None = None
        self._tg_gen: int = 0
        self._tg_token: str = ""
        self._tg_last_error: str = ""
        self._tg_last_poll_at: float | None = None

        self._outbox_thread: threading.Thread | None = None
        self._outbox_stop: threading.Event | None = None
        self._outbox_last_error: str = ""

        self._sched_thread: threading.Thread | None = None
        self._sched_stop: threading.Event | None = None
        self._sched_last_error: str = ""

        self._draining_threads: list[threading.Thread] = []

        self._tg_poll_timeout: int = 10
        self._tg_http_timeout: float = 15.0
        self._tg_backoff_min: float = 2.0
        self._tg_backoff_max: float = 30.0
        self._outbox_interval: float = 2.5
        self._scheduler_interval: float = 30.0
        self._prune_interval: float = 3600.0

    def _desired_flags(self) -> tuple[bool, str, str, bool, bool]:
        if settings.corrupt():
            return (False, "", "", False, False)
        cfg = settings.load()
        if settings.corrupt():
            return (False, "", "", False, False)

        auto = cfg.get("automation") if isinstance(cfg.get("automation"), dict) else {}
        tg_secret = get_integration_secret("telegram")
        bot_token = str(tg_secret.get("bot_token") or "").strip()
        bot_username = str(tg_secret.get("bot_username") or "").strip()

        need_tg = bool(auto.get("telegram_enabled")) and bool(bot_token)
        chat_ids = outbox._parse_chat_ids(str(auto.get("telegram_chat_ids") or ""))
        sheet_id = outbox._valid_sheet_id(str(auto.get("google_sheets_id") or ""))
        need_outbox = (bool(auto.get("telegram_enabled")) and bool(chat_ids)) or (
            bool(auto.get("google_sheets_enabled")) and bool(sheet_id)
        )
        need_sched = bool(auto.get("auto_publish_enabled")) or bool(
            auto.get("daily_discover_enabled")
        )
        return (need_tg, bot_token, bot_username, need_outbox, need_sched)

    def _is_tg_cancelled(self, gen: int, stop_ev: threading.Event) -> bool:
        with self._lock:
            return (
                not self._started
                or self._stop_event.is_set()
                or stop_ev.is_set()
                or gen != self._tg_gen
            )

    def _telegram_loop(
        self,
        gen: int,
        stop_ev: threading.Event,
        bot_token: str,
        bot_username: str,
    ) -> None:
        backoff = self._tg_backoff_min
        webhook_deleted = False

        while not self._is_tg_cancelled(gen, stop_ev):
            if not webhook_deleted:
                try:
                    telegram_bot.delete_webhook(
                        bot_token,
                        drop_pending_updates=False,
                        timeout=self._tg_http_timeout,
                    )
                    webhook_deleted = True
                    backoff = self._tg_backoff_min
                    with self._lock:
                        if gen == self._tg_gen:
                            self._tg_last_error = ""
                except Exception as exc:  # noqa: BLE001
                    if self._is_tg_cancelled(gen, stop_ev):
                        break
                    err = truncate_redacted(str(exc), extra=(bot_token,), limit=500)
                    with self._lock:
                        if gen == self._tg_gen:
                            self._tg_last_error = err
                    stop_ev.wait(timeout=backoff)
                    backoff = min(self._tg_backoff_max, backoff * 2.0)
                    continue

            try:
                telegram_bot.poll_once(
                    bot_token,
                    poll_timeout=self._tg_poll_timeout,
                    http_timeout=self._tg_http_timeout,
                    bot_username=bot_username,
                    should_continue=lambda: not self._is_tg_cancelled(gen, stop_ev),
                )
                if self._is_tg_cancelled(gen, stop_ev):
                    break
                backoff = self._tg_backoff_min
                with self._lock:
                    if gen == self._tg_gen:
                        self._tg_last_error = ""
                        self._tg_last_poll_at = time.time()
            except telegram_bot.TelegramApiError as exc:
                if self._is_tg_cancelled(gen, stop_ev):
                    break
                safe_err = truncate_redacted(str(exc), extra=(bot_token,), limit=500)
                if exc.status_code == 409:
                    safe_err = truncate_redacted(
                        f"409 Conflict (có phiên poller khác đang chạy): {safe_err}",
                        extra=(bot_token,),
                        limit=500,
                    )
                with self._lock:
                    if gen == self._tg_gen:
                        self._tg_last_error = safe_err
                stop_ev.wait(timeout=backoff)
                backoff = min(self._tg_backoff_max, backoff * 2.0)
            except Exception as exc:  # noqa: BLE001
                if self._is_tg_cancelled(gen, stop_ev):
                    break
                safe_err = truncate_redacted(str(exc), extra=(bot_token,), limit=500)
                with self._lock:
                    if gen == self._tg_gen:
                        self._tg_last_error = safe_err
                stop_ev.wait(timeout=backoff)
                backoff = min(self._tg_backoff_max, backoff * 2.0)

    def _outbox_loop(self, stop_ev: threading.Event) -> None:
        last_prune = time.monotonic()
        while not stop_ev.is_set() and not self._stop_event.is_set():
            self._outbox_wake.clear()
            try:
                while not stop_ev.is_set() and not self._stop_event.is_set():
                    processed = outbox.dispatch_due_outbox(limit=5)
                    if processed < 5:
                        break
                now_m = time.monotonic()
                if now_m - last_prune >= self._prune_interval:
                    last_prune = now_m
                    outbox.prune_old_outbox()
                with self._lock:
                    self._outbox_last_error = ""
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._outbox_last_error = truncate_redacted(str(exc), limit=500)

            if stop_ev.is_set() or self._stop_event.is_set():
                break
            self._outbox_wake.wait(timeout=self._outbox_interval)

    def _scheduler_loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set() and not self._stop_event.is_set():
            try:
                scheduler.run_tick(stop_event=stop_ev)
                with self._lock:
                    self._sched_last_error = ""
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._sched_last_error = truncate_redacted(str(exc), limit=500)

            if stop_ev.is_set() or self._stop_event.is_set():
                break
            stop_ev.wait(timeout=self._scheduler_interval)

    def start(self) -> None:
        """Khởi động trình quản lý tích hợp: phục hồi outbox kẹt và bật các luồng được cấu hình."""
        with self._lock:
            if self._started:
                self.sync_with_settings()
                return
            self._started = True
            self._stop_event.clear()
            outbox.reset_stale_processing()
            self.sync_with_settings()

    def stop(self, timeout: float = 3.0) -> None:
        """Dừng toàn bộ luồng tích hợp và chờ join sạch."""
        with self._lock:
            self._started = False
            self._stop_event.set()
            self._tg_gen += 1
            if self._tg_stop is not None:
                self._tg_stop.set()
            if self._outbox_stop is not None:
                self._outbox_stop.set()
            if self._sched_stop is not None:
                self._sched_stop.set()
            self._outbox_wake.set()

            to_join: list[threading.Thread] = [
                t
                for t in (
                    self._tg_thread,
                    self._outbox_thread,
                    self._sched_thread,
                    *self._draining_threads,
                )
                if t is not None
            ]
            self._tg_thread = None
            self._tg_stop = None
            self._tg_token = ""
            self._outbox_thread = None
            self._outbox_stop = None
            self._sched_thread = None
            self._sched_stop = None
            self._draining_threads.clear()

        cur = threading.current_thread()
        for t in to_join:
            if t is not cur and t.is_alive():
                t.join(timeout=timeout)

    def sync_with_settings(self) -> None:
        """Đồng bộ luồng nền theo settings hiện tại (no-op tuyệt đối khi chưa start)."""
        with self._lock:
            if not self._started or self._stop_event.is_set():
                return

            self._draining_threads = [t for t in self._draining_threads if t.is_alive()]
            need_tg, bot_token, bot_username, need_outbox, need_sched = self._desired_flags()

            # 1. telegram-poller
            tg_alive = self._tg_thread is not None and self._tg_thread.is_alive()
            if need_tg:
                if not tg_alive or self._tg_token != bot_token:
                    if self._tg_stop is not None:
                        self._tg_stop.set()
                    if tg_alive and self._tg_thread is not None:
                        self._draining_threads.append(self._tg_thread)
                    self._tg_gen += 1
                    gen = self._tg_gen
                    stop_ev = threading.Event()
                    t = threading.Thread(
                        target=self._telegram_loop,
                        args=(gen, stop_ev, bot_token, bot_username),
                        daemon=True,
                        name="telegram-poller",
                    )
                    self._tg_stop = stop_ev
                    self._tg_thread = t
                    self._tg_token = bot_token
                    self._tg_last_error = ""
                    t.start()
            else:
                if self._tg_stop is not None:
                    self._tg_stop.set()
                self._tg_gen += 1
                if tg_alive and self._tg_thread is not None:
                    self._draining_threads.append(self._tg_thread)
                self._tg_thread = None
                self._tg_stop = None
                self._tg_token = ""

            # 2. automation-outbox
            outbox_alive = self._outbox_thread is not None and self._outbox_thread.is_alive()
            if need_outbox:
                if not outbox_alive:
                    stop_ev = threading.Event()
                    self._outbox_wake.clear()
                    t = threading.Thread(
                        target=self._outbox_loop,
                        args=(stop_ev,),
                        daemon=True,
                        name="automation-outbox",
                    )
                    self._outbox_stop = stop_ev
                    self._outbox_thread = t
                    t.start()
            else:
                if self._outbox_stop is not None:
                    self._outbox_stop.set()
                self._outbox_wake.set()
                if outbox_alive and self._outbox_thread is not None:
                    self._draining_threads.append(self._outbox_thread)
                self._outbox_thread = None
                self._outbox_stop = None

            # 3. automation-scheduler
            sched_alive = self._sched_thread is not None and self._sched_thread.is_alive()
            if need_sched:
                if not sched_alive:
                    stop_ev = threading.Event()
                    t = threading.Thread(
                        target=self._scheduler_loop,
                        args=(stop_ev,),
                        daemon=True,
                        name="automation-scheduler",
                    )
                    self._sched_stop = stop_ev
                    self._sched_thread = t
                    t.start()
            else:
                if self._sched_stop is not None:
                    self._sched_stop.set()
                if sched_alive and self._sched_thread is not None:
                    self._draining_threads.append(self._sched_thread)
                self._sched_thread = None
                self._sched_stop = None

    def notify_outbox(self) -> None:
        """Đánh thức luồng automation-outbox ngay khi có sự kiện mới commit vào SQLite."""
        if not self._started or self._stop_event.is_set():
            return
        self._outbox_wake.set()

    def status(self) -> dict[str, Any]:
        """Trả về trạng thái tổng hợp của các luồng nền, Telegram, Outbox và Scheduler (đã redact)."""
        with self._lock:
            started = bool(self._started)
            tg_running = bool(self._tg_thread is not None and self._tg_thread.is_alive())
            outbox_running = bool(self._outbox_thread is not None and self._outbox_thread.is_alive())
            sched_running = bool(self._sched_thread is not None and self._sched_thread.is_alive())
            tg_err = redact_all(self._tg_last_error)
            tg_poll_at = self._tg_last_poll_at
            outbox_err = redact_all(self._outbox_last_error)
            sched_err = redact_all(self._sched_last_error)

        tg_st = telegram_bot.telegram_status()
        tg_st["poller_running"] = tg_running
        tg_st["last_error"] = tg_err
        tg_st["last_poll_at"] = tg_poll_at

        ob_st = outbox.outbox_summary()
        ob_st["worker_running"] = outbox_running
        ob_st["worker_error"] = outbox_err

        sc_st = scheduler.scheduler_status()
        sc_st["worker_running"] = sched_running
        sc_st["worker_error"] = sched_err

        return {
            "started": started,
            "threads": {
                "telegram_poller": tg_running,
                "automation_outbox": outbox_running,
                "automation_scheduler": sched_running,
            },
            "telegram": tg_st,
            "outbox": ob_st,
            "scheduler": sc_st,
        }


integration_manager = IntegrationManager()
