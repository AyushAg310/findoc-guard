"""Logging setup with Rich formatting for the CLI."""

# Postpone evaluation of type hints, so annotations never cost anything at import time.
from __future__ import annotations

# Python's standard logging module (loggers, levels, handlers).
import logging

# Rich's handler prints coloured, nicely formatted log lines and tracebacks.
from rich.logging import RichHandler

# Module-level flag so the handler is installed only once, however often setup is called.
_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    # We modify the module-level flag, so declare it global.
    global _CONFIGURED
    # Already configured: just change the level (e.g. --verbose on a later call) and stop.
    if _CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    # First call: configure the root logger once.
    logging.basicConfig(
        # Minimum level to show (DEBUG, INFO, WARNING, ...).
        level=level,
        # Only the message itself; Rich adds time and level in its own columns.
        format="%(message)s",
        # Time shown as the locale's clock time, e.g. [14:03:21].
        datefmt="[%X]",
        # Send every record through Rich, with pretty tracebacks and no file:line column.
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )
    # Remember that setup happened.
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    # Return the named logger (usually __name__), so each module logs under its own name.
    return logging.getLogger(name)
