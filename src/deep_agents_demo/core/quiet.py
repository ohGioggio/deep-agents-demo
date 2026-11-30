"""Keeps one harmless traceback off the terminal: ``concurrent.futures`` logs it when a worker left
running (a stopped swarm's or pipeline's model call) tries to save its state after Python began
shutting down."""
import logging

_LOGGER = "concurrent.futures"


class _QuietAtExit(logging.Filter):
    """Drops only a RuntimeError about scheduling new futures after shutdown; every other error still shows."""

    def filter(self, record: logging.LogRecord) -> bool:
        error = record.exc_info[1] if record.exc_info else None
        return not (isinstance(error, RuntimeError) and "new futures after" in str(error)
                    and "shutdown" in str(error))


def install_quiet_at_exit() -> None:
    """Add the filter to the ``concurrent.futures`` logger, at most once."""
    logger = logging.getLogger(_LOGGER)
    if not any(isinstance(f, _QuietAtExit) for f in logger.filters):
        logger.addFilter(_QuietAtExit())
