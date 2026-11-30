"""Logging configuration (console + rotating file)."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import settings

_FLAG = "_aiids_configured"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once (safe to call on every Streamlit rerun)."""
    root = logging.getLogger()
    if getattr(root, _FLAG, False):
        return
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(settings.LOG_DIR / "ids.log", maxBytes=1_000_000, backupCount=3,
                                 encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as exc:  # logging must never stop the app
        root.warning("File logging disabled: %s", exc)
    root.setLevel(level)
    setattr(root, _FLAG, True)
