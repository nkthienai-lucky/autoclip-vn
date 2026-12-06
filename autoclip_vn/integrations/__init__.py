"""Tích hợp OAuth, Google Sheets, Telegram Bot và bộ lập lịch tự động hóa nội bộ."""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset({
    "google_defaults",
    "google_oauth",
    "manager",
    "outbox",
    "scheduler",
    "sheets_logger",
    "telegram_bot",
})

_EXPORTS: dict[str, tuple[str, str]] = {
    "IntegrationManager": ("manager", "IntegrationManager"),
    "integration_manager": ("manager", "integration_manager"),
    "run_daily_discover": ("scheduler", "run_daily_discover"),
    "run_publish_due": ("scheduler", "run_publish_due"),
    "run_tick": ("scheduler", "run_tick"),
    "scheduler_status": ("scheduler", "scheduler_status"),
    "dispatch_due_outbox": ("outbox", "dispatch_due_outbox"),
    "outbox_summary": ("outbox", "outbox_summary"),
    "reset_stale_processing": ("outbox", "reset_stale_processing"),
    "connect_bot": ("telegram_bot", "connect_bot"),
    "create_pairing_code": ("telegram_bot", "create_pairing_code"),
    "disconnect_bot": ("telegram_bot", "disconnect_bot"),
    "send_test_message": ("telegram_bot", "send_test_message"),
    "telegram_status": ("telegram_bot", "telegram_status"),
    "validate_telegram_source": ("telegram_bot", "validate_telegram_source"),
    "google_status": ("google_oauth", "google_status"),
    "start_google_oauth": ("google_oauth", "start_google_oauth"),
    "complete_google_oauth": ("google_oauth", "complete_google_oauth"),
    "disconnect_google": ("google_oauth", "disconnect_google"),
    "create_autoclip_sheet": ("sheets_logger", "create_autoclip_sheet"),
    "send_test_row": ("sheets_logger", "send_test_row"),
}

__all__ = sorted(_SUBMODULES | set(_EXPORTS))


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is not None:
        submod_name, attr_name = target
        submod = importlib.import_module(f"{__name__}.{submod_name}")
        val = getattr(submod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
