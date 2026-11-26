"""Application logging.

Provides a single configured logger used by every module::

    from utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Loaded %d FAQs", len(faqs))

Logs go to the console and to ``logs/app.log`` (rotating, 1 MB x 3).
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from utils.config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_ROOT_LOGGER_NAME = "campus_chatbot"


def _build_root_logger() -> logging.Logger:
    """Create (once) and return the root application logger."""
    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    if logger.handlers:  # already configured in this process
        return logger

    logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=Path(settings.log_dir) / "app.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # A read-only filesystem (e.g. some hosted environments) must not break
        # the application; console logging is enough in that case.
        logger.warning("File logging unavailable; continuing with console only.")

    return logger


_ROOT = _build_root_logger()


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger of the configured application logger."""
    if not name or name == _ROOT_LOGGER_NAME:
        return _ROOT
    # Keep names readable: "core.chatbot_engine" instead of "__main__" chains.
    clean = name.replace("__main__", "campus_chatbot")
    if clean.startswith(_ROOT_LOGGER_NAME):
        return logging.getLogger(clean)
    return _ROOT.getChild(clean)
