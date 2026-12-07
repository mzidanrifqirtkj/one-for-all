"""MCP server exposing the shared project memory over stdio."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .store import DEFAULT_PROJECT, MemoryStore

INSTRUCTIONS = (
    "Shared long-term project memory. Search it at the start of a task and write "
    "decisions, conventions and gotchas you would otherwise have to rediscover."
)


def build_server(store: MemoryStore | None = None) -> MCPServer:
    memory = store or MemoryStore()
    server = MCPServer(
        "fcc-memory",
        title="FCC project memory",
        description="Model-agnostic long-term project memory.",
        instructions=INSTRUCTIONS,
    )

    @server.tool(description="Search saved project notes. Use at the start of a task.")
    def memory_search(query: str, project: str = DEFAULT_PROJECT) -> str:
        notes = memory.search(query, project=project)
        if not notes:
            return f"no notes matched {query!r} in {project}"
        return "\n\n".join(note.render() for note in notes)

    @server.tool(
        description=(
            "Save one durable note: a decision, a convention, or a gotcha. "
            "Write it once; do not log progress."
        )
    )
    def memory_write(
        title: str,
        content: str,
        tags: list[str] | None = None,
        project: str = DEFAULT_PROJECT,
    ) -> str:
        note = memory.write(
            project=project, title=title, content=content, tags=tags or ()
        )
        return f"wrote {note.id} to {note.project}/{note.title}"

    @server.tool(description="List saved notes for a project.")
    def memory_list(project: str = DEFAULT_PROJECT) -> str:
        notes = memory.list_notes(project=project)
        if not notes:
            return f"no notes in {project}"
        return "\n".join(note.summary() for note in notes)

    @server.tool(description="Delete one note by id.")
    def memory_delete(note_id: str) -> str:
        removed = memory.delete(note_id)
        return f"deleted {note_id}" if removed else f"no note with id {note_id}"

    return server


@dataclass
class _Args:
    dir: Path | None = None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fcc-memory", description="Shared project memory MCP server."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="memory directory (default: $FCC_MEMORY_DIR or ~/.fcc/memory)",
    )
    args = parser.parse_args(argv, namespace=_Args())
    build_server(MemoryStore(args.dir)).run("stdio")
