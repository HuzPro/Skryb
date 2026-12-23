import logging
import re
import stat
import threading
import time
import uuid
from datetime import UTC, datetime
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path
from queue import SimpleQueue

from skryb.core.debug_logger import SkrybConsoleHandler

_LOGGER_NAME = "skryb"
_FORMAT = "%(asctime)s [%(levelname)-5s] %(name)s: %(message)s"
_started_at = time.perf_counter()
_started_at_utc = datetime.now(UTC)
_session_id = ""
SESSION_MARKER = ".skryb-session"
_LAST_LINES_SECONDS = 1.0


class _SessionLog(QueueHandler):
    """Written on a thread of its own: a busy disk can take seconds for one line, and a dictation logs as it goes."""

    def __init__(self, path: Path) -> None:
        super().__init__(SimpleQueue())
        self._file = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        self._file.setFormatter(logging.Formatter(_FORMAT))
        self._writer = threading.Thread(target=self._write, name="session-log", daemon=True)
        self._writer.start()

    def _write(self) -> None:
        while (record := self.queue.get()) is not None:
            self._file.handle(record)
        self._file.close()

    def close(self) -> None:
        """Waits for the last lines, but not for a disk that has stopped answering."""
        self.queue.put_nowait(None)
        self._writer.join(_LAST_LINES_SECONDS)
        super().close()


_session_handler: _SessionLog | None = None


def is_owned_session(path: Path) -> bool:
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", path.name):
        return False
    marker = path / SESSION_MARKER
    try:
        for item in (path, marker):
            attributes = item.lstat()
            if stat.S_ISLNK(attributes.st_mode) or (
                getattr(attributes, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return False
        identifier = marker.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return False
    return (
        re.fullmatch(r"[0-9a-f]{32}", identifier) is not None
        and path.name.endswith("-" + identifier[:8])
    )


def begin_startup_timing() -> None:
    global _started_at, _started_at_utc
    from skryb.core.host_bridge import host_start_elapsed_seconds

    now = time.perf_counter()
    prior = host_start_elapsed_seconds()
    _started_at = now - prior if prior is not None else now
    _started_at_utc = datetime.now(UTC)


def initialize_session_log(
    diagnostics_dir: Path, *, console: bool = False,
) -> Path:
    global _session_id, _session_handler
    _session_id = uuid.uuid4().hex
    session_name = (
        f"{_started_at_utc.strftime('%Y%m%dT%H%M%SZ')}-{_session_id[:8]}"
    )
    session_dir = diagnostics_dir / session_name
    session_dir.mkdir(parents=True, exist_ok=False)
    (session_dir / SESSION_MARKER).write_text(_session_id, encoding="ascii")
    path = session_dir / "session.log"
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    if _session_handler is not None:
        logger.removeHandler(_session_handler)
        _session_handler.close()
    _session_handler = _SessionLog(path)
    logger.addHandler(_session_handler)
    if console and not any(
        isinstance(item, SkrybConsoleHandler) for item in logger.handlers
    ):
        console_handler = SkrybConsoleHandler()
        console_handler.setLevel(logging.INFO)
        logger.addHandler(console_handler)
    logger.propagate = False
    logger.info("session-start id=%s", _session_id)
    from skryb._bundle import unused_because
    from skryb.core.host_bridge import early_tray_ms

    if unused_because:
        logger.info("not started from modules.bin: %s", unused_because)
    else:
        logger.info("started from modules.bin")
    early_ms = early_tray_ms()
    if early_ms is not None:
        logger.info("milestone=early-tray-visible elapsed_ms=%d session=%s", round(early_ms), _session_id)
    milestone("process-start")
    return session_dir


def finish_session_log() -> None:
    """For an end that skips Python's own shutdown, which would do it."""
    if _session_handler is not None:
        _session_handler.close()


def milestone(name: str) -> None:
    logging.getLogger(_LOGGER_NAME).info(
        "milestone=%s elapsed_ms=%d session=%s",
        name,
        round((time.perf_counter() - _started_at) * 1000),
        _session_id,
    )


def process_started_at() -> datetime:
    return _started_at_utc


def process_uptime_seconds() -> float:
    return time.perf_counter() - _started_at


def session_id() -> str:
    return _session_id
