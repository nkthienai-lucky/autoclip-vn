"""Điểm vào `python -m autoclip_vn ...` (hỗ trợ freeze_support trên Windows/macOS)."""

from __future__ import annotations

import multiprocessing

from .cli import app


def main() -> None:
    multiprocessing.freeze_support()
    app()


if __name__ == "__main__":
    main()
