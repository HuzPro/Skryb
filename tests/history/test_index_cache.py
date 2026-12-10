import concurrent.futures
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from skryb.history.entries import HistoryIndex, load_history
from skryb.history.service import HistoryService


def _write_session(root: Path, name: str, events: list[dict[str, object]]) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(event, ensure_ascii=False) for event in events]
    (folder / "session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _transcription(index: int, at: datetime, text: str, **extra: object) -> dict[str, object]:
    return {
        "event": "transcription",
        "index": index,
        "requested_at": at.isoformat().replace("+00:00", "Z"),
        "audio_seconds": 2.5,
        "text": text,
        "is_empty": not text.strip(),
        "error": None,
        **extra,
    }


def _wait_for_file(path: Path, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_persisted_history_index_matches_uncached_load_across_thousands_of_entries(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    cache_path = tmp_path / "cache" / "history-index.json"
    base = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    for session_num in range(12):
        name = f"202611{session_num + 1:02d}T090000Z-{session_num:08x}"
        events: list[dict[str, object]] = []
        for idx in range(1, 201):
            at = base + timedelta(days=session_num, seconds=idx * 5)
            if idx % 25 == 0:
                text = ""
            elif idx % 17 == 0:
                text = "Café résumé — سلام ✓"
            elif idx % 13 == 0:
                text = "Repeated duplicate phrase for cache verification."
            else:
                text = f"Sample dictation {session_num}-{idx}"
            events.append(_transcription(idx, at, text, typed=text))
        _write_session(logs, name, events)

    expected = load_history(logs)
    first = HistoryIndex(cache_path=cache_path)
    loaded_first = first.load(logs)
    assert loaded_first == expected
    _wait_for_file(cache_path)
    assert cache_path.is_file()

    # Fresh instance loads from the NVMe cache file without re-parsing unchanged sessions.
    second = HistoryIndex(cache_path=cache_path)
    second.warm_from_disk(logs)
    assert second.load(logs) == expected


def test_history_index_reloads_a_session_when_new_lines_or_deletions_arrive(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    cache_path = tmp_path / "cache" / "history-index.json"
    at = datetime(2026, 11, 10, 14, 0, tzinfo=UTC)
    session_name = "20261110T140000Z-a1b2c3d4"
    folder = _write_session(logs, session_name, [
        _transcription(1, at, "First dictation"),
        _transcription(2, at + timedelta(seconds=10), "Second dictation"),
    ])

    service = HistoryService(logs, lambda _path, _cb: None, stop=lambda: None, cache_path=cache_path)
    assert [e.text for e in service.entries()] == ["Second dictation", "First dictation"]
    initial_usage = service.usage()
    assert initial_usage.all.dictations == 2

    # Appending a new dictation changes session.jsonl size/mtime and shows up immediately.
    with (folder / "session.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_transcription(3, at + timedelta(seconds=20), "Third dictation")) + "\n")
    entries = service.entries()
    assert [e.text for e in entries] == ["Third dictation", "Second dictation", "First dictation"]
    assert service.usage().all.dictations == 3

    # Deleting an entry immediately removes it from both entries() and usage().
    service.delete(entries[0])
    assert [e.text for e in service.entries()] == ["Second dictation", "First dictation"]
    assert service.usage().all.dictations == 2


def test_history_index_still_tracks_external_transcript_deletion_when_inline_text_is_blank(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    cache_path = tmp_path / "cache" / "history-index.json"
    at = datetime(2026, 11, 12, 8, 30, tzinfo=UTC)
    folder = _write_session(logs, "20261112T083000Z-11223344", [
        {
            "event": "transcription",
            "index": 1,
            "requested_at": at.isoformat().replace("+00:00", "Z"),
            "audio_seconds": 1.2,
            "text": "",
            "is_empty": False,
            "transcript_path": "transcripts/0001.txt",
            "error": None,
        },
    ])
    transcript = folder / "transcripts" / "0001.txt"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("External transcript content", encoding="utf-8")

    index = HistoryIndex(cache_path=cache_path)
    assert [e.text for e in index.load(logs)] == ["External transcript content"]

    # Removing the external file hides the entry even though session.jsonl did not change.
    transcript.unlink()
    assert index.load(logs) == []


def test_history_index_recovers_from_corrupt_cache_and_handles_concurrent_readers(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    cache_path = tmp_path / "cache" / "history-index.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("{corrupt json", encoding="utf-8")
    at = datetime(2026, 11, 15, 11, 0, tzinfo=UTC)
    _write_session(logs, "20261115T110000Z-deadbeef", [
        _transcription(1, at, "Concurrent test dictation"),
    ])

    service = HistoryService(logs, lambda _path, _cb: None, stop=lambda: None, cache_path=cache_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(service.usage),
            pool.submit(service.entries, "", 30),
            pool.submit(service.usage),
            pool.submit(service.entries, "concurrent", 30),
        ]
        results = [f.result() for f in futures]

    assert results[0].all.dictations == 1
    assert len(results[1]) == 1
    assert results[2] == results[0]
    assert len(results[3]) == 1


def test_history_index_isolates_different_log_roots_sharing_one_cache_file(tmp_path: Path) -> None:
    logs_a = tmp_path / "logs-a"
    logs_b = tmp_path / "logs-b"
    cache_path = tmp_path / "cache" / "history-index.json"
    at = datetime(2026, 11, 18, 10, 0, tzinfo=UTC)
    _write_session(logs_a, "20261118T100000Z-aaaaaaaa", [_transcription(1, at, "From folder A")])
    _write_session(logs_b, "20261118T100000Z-bbbbbbbb", [_transcription(1, at, "From folder B")])

    index_a = HistoryIndex(cache_path=cache_path)
    assert [e.text for e in index_a.load(logs_a)] == ["From folder A"]
    _wait_for_file(cache_path)

    index_b = HistoryIndex(cache_path=cache_path)
    assert [e.text for e in index_b.load(logs_b)] == ["From folder B"]
