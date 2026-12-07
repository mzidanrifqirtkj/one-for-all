"""Markdown notes with a SQLite FTS5 index, shared by every harness.

One directory per project holds human-editable ``.md`` files. The SQLite index
is derived state: it is rebuilt from the files whenever they change.
"""

import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from free_claude_code.config import paths

DIR_ENV = "FCC_MEMORY_DIR"
ROOT_DIRNAME = "memory"
INDEX_FILENAME = ".index.sqlite"
DEFAULT_PROJECT = "default"
MAX_QUERY_TOKENS = 16
BUSY_TIMEOUT = 10.0
_RETRY_DELAY = 0.02

# PRAGMA journal_mode / executescript take a write lock; the MCP server runs
# each tool call in its own thread, so serialise index setup in-process.
_INIT_LOCK = threading.Lock()

_PROJECT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_TAG_SPLIT_RE = re.compile(r"[,\s]+")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    updated TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_project ON notes(project);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    id UNINDEXED, title, content, tags, tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
    INSERT INTO notes_fts(id, title, content, tags)
    VALUES (new.id, new.title, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
    DELETE FROM notes_fts WHERE id = old.id;
    INSERT INTO notes_fts(id, title, content, tags)
    VALUES (new.id, new.title, new.content, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
    DELETE FROM notes_fts WHERE id = old.id;
END;
"""


@dataclass(frozen=True, slots=True)
class Note:
    id: str
    project: str
    title: str
    tags: tuple[str, ...]
    content: str
    updated: str

    def summary(self) -> str:
        tags = f" [{', '.join(self.tags)}]" if self.tags else ""
        return f"{self.id}  {self.project}/{self.title}{tags}  ({self.updated})"

    def render(self) -> str:
        """Return a compact block for a model to read."""
        tags = f"tags: {', '.join(self.tags)}" if self.tags else "tags: -"
        return (
            f"## {self.title}\n"
            f"id: {self.id}  project: {self.project}  updated: {self.updated}\n"
            f"{tags}\n\n{self.content.strip()}"
        )


def memory_root() -> Path:
    override = os.environ.get(DIR_ENV)
    if override:
        return Path(override).expanduser()
    return paths.config_dir_path() / ROOT_DIRNAME


def project_segment(project: str | None) -> str:
    name = (project or DEFAULT_PROJECT).strip()
    if not _PROJECT_RE.fullmatch(name):
        raise ValueError(f"invalid project name {project!r}")
    return name


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every token, any of them."""
    tokens = [match.group(0) for match in _TOKEN_RE.finditer(text.lower())]
    return " OR ".join(f'"{token}"' for token in tokens[:MAX_QUERY_TOKENS])


def _slug(title: str) -> str:
    slug = _SLUG_RE.sub("-", title.lower()).strip("-")[:48]
    return slug or "note"


def _parse_tags(raw: str) -> tuple[str, ...]:
    return tuple(tag for tag in _TAG_SPLIT_RE.split(raw) if tag)


Row = tuple[object, ...]


def _rows(
    db: sqlite3.Connection, statement: str, params: Sequence[object] = ()
) -> list[Row]:
    return cast("list[Row]", db.execute(statement, params).fetchall())


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _number(value: object) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def _note(row: Row) -> Note:
    return Note(
        id=_text(row[0]),
        project=_text(row[1]),
        title=_text(row[2]),
        content=_text(row[3]),
        tags=_parse_tags(_text(row[4])),
        updated=_text(row[5]),
    )


def _frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3)
    if end < 0:
        return {}, text
    fields: dict[str, str] = {}
    for line in text[4:end].splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip().lower()] = value.strip()
    return fields, text[end + 5 :]


def _read_note(path: Path) -> Note | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        return None
    fields, body = _frontmatter(text)
    note_id = fields.get("id") or path.stem.split("-", 1)[0]
    title = fields.get("title") or path.stem.partition("-")[2] or path.stem
    return Note(
        id=note_id,
        project=path.parent.name,
        title=title,
        tags=_parse_tags(fields.get("tags", "")),
        content=body.strip(),
        updated=fields.get("created", ""),
    )


class MemoryStore:
    """Notes under ``root/<project>/<id>-<slug>.md`` plus a derived index."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or memory_root()

    def _connect(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / INDEX_FILENAME
        deadline = time.monotonic() + BUSY_TIMEOUT
        while True:
            db = sqlite3.connect(path, timeout=BUSY_TIMEOUT)
            db.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT * 1000)}")
            try:
                # Switching to WAL takes an exclusive lock and ignores
                # busy_timeout, so other processes must retry.
                with _INIT_LOCK:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.executescript(_SCHEMA)
            except sqlite3.OperationalError as exc:
                db.close()
                if "locked" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(_RETRY_DELAY)
                continue
            return db

    @contextmanager
    def _db(self) -> Generator[sqlite3.Connection]:
        db = self._connect()
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def _indexed(self, db: sqlite3.Connection) -> dict[str, tuple[str, float, int]]:
        rows = _rows(db, "SELECT path, id, mtime, size FROM notes")
        return {
            _text(row[0]): (_text(row[1]), _number(row[2]), int(_number(row[3])))
            for row in rows
        }

    def refresh(self) -> None:
        """Re-read changed files and drop rows for deleted ones."""
        if not self.root.is_dir():
            return
        with self._db() as db:
            known = self._indexed(db)
            seen: set[str] = set()
            for path in sorted(self.root.glob("*/*.md")):
                if path.parent.name.startswith("."):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                key = str(path)
                seen.add(key)
                previous = known.get(key)
                if (
                    previous
                    and previous[1] == stat.st_mtime
                    and previous[2] == stat.st_size
                ):
                    continue
                note = _read_note(path)
                if note is None:
                    continue
                # The id can change when a file is edited by hand.
                db.execute("DELETE FROM notes WHERE path = ?", (key,))
                db.execute(
                    "INSERT OR REPLACE INTO notes"
                    " (id, project, title, content, tags, path, updated, mtime, size)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        note.id,
                        note.project,
                        note.title,
                        note.content,
                        " ".join(note.tags),
                        key,
                        note.updated,
                        stat.st_mtime,
                        stat.st_size,
                    ),
                )
            for path in known.keys() - seen:
                db.execute("DELETE FROM notes WHERE path = ?", (path,))

    def write(
        self,
        *,
        project: str | None,
        title: str,
        content: str,
        tags: Sequence[str] = (),
    ) -> Note:
        segment = project_segment(project)
        clean_title = " ".join(title.split()) or "untitled"
        clean_tags = tuple(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))
        note_id = uuid.uuid4().hex[:10]
        created = datetime.now(UTC).isoformat(timespec="seconds")
        directory = self.root / segment
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{note_id}-{_slug(clean_title)}.md"
        header = [
            "---",
            f"id: {note_id}",
            f"title: {clean_title}",
            f"tags: {', '.join(clean_tags)}",
            f"created: {created}",
            "---",
            "",
        ]
        path.write_text("\n".join(header) + content.strip() + "\n", encoding="utf-8")
        note = Note(
            id=note_id,
            project=segment,
            title=clean_title,
            tags=clean_tags,
            content=content.strip(),
            updated=created,
        )
        stat = path.stat()
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO notes"
                " (id, project, title, content, tags, path, updated, mtime, size)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    note.id,
                    note.project,
                    note.title,
                    note.content,
                    " ".join(note.tags),
                    str(path),
                    note.updated,
                    stat.st_mtime,
                    stat.st_size,
                ),
            )
        return note

    def search(
        self, query: str, *, project: str | None = None, limit: int = 10
    ) -> list[Note]:
        match = fts_query(query)
        if not match:
            return []
        self.refresh()
        select = (
            "SELECT n.id, n.project, n.title, n.content, n.tags, n.updated"
            " FROM notes_fts f JOIN notes n ON n.id = f.id"
            " WHERE notes_fts MATCH ?"
        )
        params: list[object] = [match]
        if project is not None:
            select += " AND n.project = ?"
            params.append(project_segment(project))
        select += " ORDER BY bm25(notes_fts, 10.0, 1.0, 5.0) LIMIT ?"
        params.append(max(1, limit))
        with self._db() as db:
            rows = _rows(db, select, params)
        return [_note(row) for row in rows]

    def list_notes(self, *, project: str | None = None) -> list[Note]:
        self.refresh()
        select = "SELECT id, project, title, content, tags, updated FROM notes"
        params: list[object] = []
        if project is not None:
            select += " WHERE project = ?"
            params.append(project_segment(project))
        select += " ORDER BY updated DESC, title"
        with self._db() as db:
            rows = _rows(db, select, params)
        return [_note(row) for row in rows]

    def delete(self, note_id: str) -> bool:
        self.refresh()
        with self._db() as db:
            stored = _rows(
                db, "SELECT path FROM notes WHERE id = ?", (note_id.strip(),)
            )
            if not stored:
                return False
            Path(_text(stored[0][0])).unlink(missing_ok=True)
            db.execute("DELETE FROM notes WHERE id = ?", (note_id.strip(),))
        return True
