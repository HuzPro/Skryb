import logging
import re
import threading
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path

import pytest

from skryb.core.debug_logger import SkrybConsoleHandler
from skryb.core.startup_log import (
    begin_startup_timing,
    initialize_session_log,
    is_owned_session,
    milestone,
)


def _file_handlers() -> list[logging.Handler]:
    return [
        handler for handler in logging.getLogger("skryb").handlers
        if isinstance(handler, QueueHandler)
    ]


def _finished(session_dir: Path) -> str:
    """The log's text, with its last line."""
    for handler in _file_handlers():
        handler.close()
    return (session_dir / "session.log").read_text(encoding="utf-8")


def _console_handlers() -> list[logging.Handler]:
    return [
        handler for handler in logging.getLogger("skryb").handlers
        if isinstance(handler, SkrybConsoleHandler)
    ]


class TestStartupLog:
    def test_should_write_session_id_and_named_milestones(self, tmp_path) -> None:
        begin_startup_timing()
        session_dir = initialize_session_log(tmp_path)
        assert is_owned_session(session_dir)
        milestone("Tk-created")
        milestone("config-loaded")
        milestone("tray-visible")
        milestone("engine-load-started")
        milestone("model-loaded")
        milestone("warm-ready")
        logger = logging.getLogger("skryb")
        handlers = _file_handlers()
        text = _finished(session_dir)
        try:
            assert "session-start id=" in text
            for name in (
                "process-start",
                "Tk-created",
                "config-loaded",
                "tray-visible",
                "engine-load-started",
                "model-loaded",
                "warm-ready",
            ):
                assert f"milestone={name}" in text
            assert re.fullmatch(
                r"\d{8}T\d{6}Z-[0-9a-f]{8}", session_dir.name,
            )
        finally:
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()

    @pytest.mark.parametrize(("unused_because", "line"), [
        ("", "started from modules.bin"),
        ("greeting.py has changed", "not started from modules.bin: greeting.py has changed"),
    ])
    def test_every_log_says_once_whether_skryb_started_from_its_one_file_and_if_not_why(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unused_because: str, line: str,
    ) -> None:
        monkeypatch.setattr("skryb._bundle.unused_because", unused_because)
        try:
            text = _finished(initialize_session_log(tmp_path))
        finally:
            for handler in _file_handlers():
                logging.getLogger("skryb").removeHandler(handler)
                handler.close()

        assert [found.split("skryb: ")[1] for found in text.splitlines() if "modules.bin" in found] == [line]

    def test_a_disk_that_doesnt_answer_holds_up_nobody_who_logs_and_gets_every_line_later(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        disk_answers, write = threading.Event(), RotatingFileHandler.emit

        def once_it_answers(file: RotatingFileHandler, record: logging.LogRecord) -> None:
            disk_answers.wait(60)
            write(file, record)

        session_dir = initialize_session_log(tmp_path)
        monkeypatch.setattr(RotatingFileHandler, "emit", once_it_answers)
        said = [f"Recording stopped: {seconds}.4s of audio. Transcribing…" for seconds in range(200)]
        log = logging.getLogger("skryb.transcription_use_case")
        dictation = threading.Thread(target=lambda: [log.info("%s", line) for line in said], daemon=True)
        try:
            dictation.start()
            dictation.join(10)
            assert not dictation.is_alive()
            disk_answers.set()
            text = _finished(session_dir)
        finally:
            disk_answers.set()
            for handler in _file_handlers():
                logging.getLogger("skryb").removeHandler(handler)
                handler.close()

        assert [line.split("use_case: ")[1] for line in text.splitlines() if "use_case: " in line] == said

    def test_should_not_duplicate_handlers_on_reinitialization(
        self, tmp_path,
    ) -> None:
        logger = logging.getLogger("skryb")
        try:
            initialize_session_log(tmp_path / "first", console=True)
            initialize_session_log(tmp_path / "second", console=True)
            assert len(_file_handlers()) == 1
            assert len(_console_handlers()) == 1
        finally:
            for handler in _file_handlers() + _console_handlers():
                logger.removeHandler(handler)
                handler.close()

    def test_should_add_a_console_handler_despite_a_foreign_stream_handler(
        self, tmp_path: Path,
    ) -> None:
        logger = logging.getLogger("skryb")
        foreign_handler = logging.StreamHandler()
        logger.addHandler(foreign_handler)
        try:
            initialize_session_log(tmp_path / "log", console=True)

            assert len(_console_handlers()) == 1
        finally:
            logger.removeHandler(foreign_handler)
            for handler in _file_handlers() + _console_handlers():
                logger.removeHandler(handler)
                handler.close()
