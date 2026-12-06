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
    # google_defaults
    "resolve_google_client": ("google_defaults", "resolve_google_client"),
    # google_oauth
    "GoogleAuthError": ("google_oauth", "GoogleAuthError"),
    "build_redirect_uri": ("google_oauth", "build_redirect_uri"),
    "disconnect_google": ("google_oauth", "disconnect_google"),
    "google_status": ("google_oauth", "google_status"),
    "handle_callback": ("google_oauth", "handle_callback"),
    "refresh_google_access_token": ("google_oauth", "refresh_google_access_token"),
    "start_oauth": ("google_oauth", "start_oauth"),
    "validate_public_url": ("google_oauth", "validate_public_url"),
    # sheets_logger
    "SheetsError": ("sheets_logger", "SheetsError"),
    "append_event_row": ("sheets_logger", "append_event_row"),
    "create_events_spreadsheet": ("sheets_logger", "create_events_spreadsheet"),
    "extract_sheet_id": ("sheets_logger", "extract_sheet_id"),
    "test_sheets_connection": ("sheets_logger", "test_sheets_connection"),
    # telegram_bot
    "TelegramApiError": ("telegram_bot", "TelegramApiError"),
    "connect_bot": ("telegram_bot", "connect_bot"),
    "create_pairing_code": ("telegram_bot", "create_pairing_code"),
    "delete_webhook": ("telegram_bot", "delete_webhook"),
    "disconnect_bot": ("telegram_bot", "disconnect_bot"),
    "format_event_message": ("telegram_bot", "format_event_message"),
    "handle_update": ("telegram_bot", "handle_update"),
    "poll_once": ("telegram_bot", "poll_once"),
    "send_test_message": ("telegram_bot", "send_test_message"),
    "send_text": ("telegram_bot", "send_text"),
    "telegram_status": ("telegram_bot", "telegram_status"),
    "validate_bot_token": ("telegram_bot", "validate_bot_token"),
    "validate_telegram_source": ("telegram_bot", "validate_telegram_source"),
    # outbox
    "claim_due_outbox": ("outbox", "claim_due_outbox"),
    "dispatch_due_outbox": ("outbox", "dispatch_due_outbox"),
    "dispatch_outbox_item": ("outbox", "dispatch_outbox_item"),
    "enqueue_from_tx": ("outbox", "enqueue_from_tx"),
    "ensure_schema": ("outbox", "ensure_schema"),
    "get_state": ("outbox", "get_state"),
    "outbox_summary": ("outbox", "outbox_summary"),
    "prune_old_outbox": ("outbox", "prune_old_outbox"),
    "reset_stale_processing": ("outbox", "reset_stale_processing"),
    "set_state": ("outbox", "set_state"),
    # scheduler
    "run_daily_discover": ("scheduler", "run_daily_discover"),
    "run_publish_due": ("scheduler", "run_publish_due"),
    "run_tick": ("scheduler", "run_tick"),
    "scheduler_status": ("scheduler", "scheduler_status"),
    # manager
    "IntegrationManager": ("manager", "IntegrationManager"),
    "integration_manager": ("manager", "integration_manager"),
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
