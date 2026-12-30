"""Centralised logging setup (console + rotating file, failure-safe)."""

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s - %(message)s"
_configured = False


def get_logger(name: str = "breast_cancer_prediction") -> logging.Logger:
    """Return a configured logger; file logging is best-effort only."""
    global _configured
    logger = logging.getLogger(name)
    if not _configured:
        level = os.environ.get("LOG_LEVEL", "INFO").upper()
        logging.basicConfig(level=level, format=_LOG_FORMAT)
        try:
            log_dir = Path(__file__).resolve().parents[3] / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                log_dir / "running_logs.log", maxBytes=1_000_000, backupCount=3
            )
            handler.setFormatter(logging.Formatter(_LOG_FORMAT))
            logging.getLogger().addHandler(handler)
        except OSError:
            pass  # Console logging still works (e.g. read-only container FS)
        _configured = True
    return logger


logger = get_logger()
