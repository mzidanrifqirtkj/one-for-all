"""Memory store behaviour: files on disk, index in SQLite FTS5."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from free_claude_code.memory.store import (
    MemoryStore,
    fts_query,
    project_segment,
)


def test_write_creates_a_human_editable_markdown_file(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    note = store.write(
        project="one-for-all",
        title="Router locks the tier per turn",
        content="The tier is decided once per turn and only escalates.",
        tags=["routing", "decision"],
    )
    path = tmp_path / "one-for-all" / f"{note.id}-router-locks-the-tier-per-turn.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "tags: routing, decision" in text
    assert text.endswith("only escalates.\n")


def test_search_finds_a_note_written_in_another_session(tmp_path: Path) -> None:
    writer = MemoryStore(tmp_path)
    writer.write(
        project="p",
        title="Escalation cap",
        content="Heuristic escalation is capped at STANDARD.",
        tags=["routing"],
    )
    reader = MemoryStore(tmp_path)
    hits = reader.search("escalation standard", project="p")
    assert [note.title for note in hits] == ["Escalation cap"]


def test_search_is_scoped_to_the_project(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.write(project="a", title="Shared word", content="cache warm")
    store.write(project="b", title="Shared word", content="cache warm")
    assert len(store.search("cache", project="a")) == 1
    assert len(store.search("cache")) == 2


def test_editing_the_file_is_picked_up_by_the_next_search(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    note = store.write(project="p", title="Note", content="alpha")
    path = next((tmp_path / "p").glob(f"{note.id}-*.md"))
    path.write_text("---\nid: x\ntitle: Note\n---\n\nbeta\n", encoding="utf-8")

    assert [note.content for note in store.search("beta", project="p")] == ["beta"]
    assert store.search("alpha", project="p") == []


def test_delete_removes_file_and_index_entry(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    note = store.write(project="p", title="Gone", content="ephemeral")
    assert store.delete(note.id) is True
    assert not list((tmp_path / "p").glob("*.md"))
    assert store.search("ephemeral", project="p") == []
    assert store.delete(note.id) is False


def test_invalid_project_names_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid project name"):
        project_segment("../etc")
    with pytest.raises(ValueError, match="invalid project name"):
        MemoryStore(tmp_path).write(project="a/b", title="t", content="c")


def test_fts_query_quotes_every_token_and_survives_punctuation() -> None:
    assert fts_query("Router, lock!") == '"router" OR "lock"'
    assert fts_query("   ") == ""
    assert '""' not in fts_query('"; DROP TABLE notes; --')


def test_pipelined_tool_calls_do_not_hit_database_is_locked(tmp_path: Path) -> None:
    # MCP runs sync tools on worker threads, so back-to-back tool calls open the
    # index concurrently. Switching a fresh database to WAL takes an exclusive
    # lock that busy_timeout ignores, so index setup has to retry.
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": dict[str, object](),
                "clientInfo": {"name": "test", "version": "1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_write",
                "arguments": {"project": "p", "title": "T", "content": "c"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "c", "project": "p"},
            },
        },
    ]
    stdin = "".join(json.dumps(r) + "\n" for r in requests)

    for attempt in range(5):
        root = tmp_path / str(attempt)
        env = {**os.environ, "FCC_MEMORY_DIR": str(root)}
        proc = subprocess.run(
            [sys.executable, "-m", "free_claude_code.memory"],
            input=stdin,
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        combined = proc.stdout + proc.stderr
        assert "database is locked" not in combined, combined

    notes = list((root / "p").glob("*.md"))
    assert len(notes) == 1
    assert "c" in notes[0].read_text(encoding="utf-8")
