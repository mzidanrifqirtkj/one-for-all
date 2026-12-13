import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from free_claude_code.autorouter.report import read_tail, read_window

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def _row(ts: datetime, served: str = "light") -> dict[str, object]:
    return {
        "ts": ts.isoformat(),
        "served": served,
        "input_tokens": 10,
        "latency_ms": 50,
        "model": "open_router/x",
    }


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_read_window_keeps_only_rows_inside_window(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW), _row(NOW - timedelta(days=30))])
    window = read_window(path, NOW - timedelta(days=7))
    assert len(window.rows) == 1
    assert window.truncated is False
    assert window.offset == path.stat().st_size


def test_read_window_missing_file_is_empty(tmp_path: Path) -> None:
    window = read_window(tmp_path / "absent.jsonl", NOW - timedelta(days=1))
    assert window.rows == ()
    assert window.offset == 0
    assert window.skipped_lines == 0


def test_read_window_skips_malformed_lines_and_counts_them(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    path.write_text(
        json.dumps(_row(NOW)) + "\nnot json\n" + json.dumps(_row(NOW)) + "\n",
        encoding="utf-8",
    )
    window = read_window(path, NOW - timedelta(days=1))
    assert len(window.rows) == 2
    assert window.skipped_lines == 1


def test_read_window_flags_truncation_at_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW) for _ in range(500)])
    window = read_window(path, NOW - timedelta(days=1), chunk=64, cap=256)
    assert window.truncated is True
    assert len(window.rows) < 500
    assert window.skipped_lines == 0


def test_read_tail_returns_only_new_lines(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    _write(path, [_row(NOW)])
    first = read_window(path, NOW - timedelta(days=1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(NOW, "heavy")) + "\n")
    tail = read_tail(path, first.offset, NOW - timedelta(days=1))
    assert len(tail.rows) == 1
    assert tail.rows[0]["served"] == "heavy"
    assert tail.offset > first.offset
