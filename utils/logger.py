"""
utils/logger.py
Centralised logging for the entire pipeline.
"""

import logging
import sys
from pathlib import Path

try:
    from rich.logging import RichHandler
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str = "fashion-retrieval", level: str = "INFO",
               log_file: str | None = None, rich_console: bool = True) -> logging.Logger:
    """
    Return (or create) a named logger.

    Parameters
    ----------
    name         : Logger namespace, e.g. "indexer.vlm_parser"
    level        : Logging level string – DEBUG | INFO | WARNING | ERROR
    log_file     : Optional path to write logs to disk.
    rich_console : Use rich for coloured console output if available.
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # Console handler
    if rich_console and RICH_AVAILABLE:
        console_handler = RichHandler(
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
        console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter(fmt, datefmt))

    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(fmt, datefmt))
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger
