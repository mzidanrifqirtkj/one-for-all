"""The four MCP tools, exercised through a real client session."""

import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import CallToolResult, TextContent

from free_claude_code.memory.server import build_server
from free_claude_code.memory.store import MemoryStore

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@asynccontextmanager
async def session(store: MemoryStore) -> AsyncGenerator[ClientSession]:
    server = build_server(store)._lowlevel_server
    async with create_client_server_memory_streams() as (client, srv):
        c_read, c_write = client
        s_read, s_write = srv
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                server.run, s_read, s_write, server.create_initialization_options()
            )
            async with ClientSession(c_read, c_write) as open_session:
                await open_session.initialize()
                yield open_session
            tg.cancel_scope.cancel()


def text(result: object) -> str:
    if not isinstance(result, CallToolResult):
        return ""
    return "\n".join(b.text for b in result.content if isinstance(b, TextContent))


async def test_all_four_tools_are_exposed(tmp_path: Path) -> None:
    async with session(MemoryStore(tmp_path)) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}
    assert names == {"memory_search", "memory_list", "memory_write", "memory_delete"}


async def test_write_then_search_then_delete(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    async with session(store) as client:
        wrote = text(
            await client.call_tool(
                "memory_write",
                {
                    "title": "Tier locking",
                    "content": "A turn only escalates, never de-escalates.",
                    "tags": ["routing"],
                },
            )
        )
        assert "wrote" in wrote

        found = text(await client.call_tool("memory_search", {"query": "escalates"}))
        assert "Tier locking" in found
        assert "never de-escalates" in found

        listed = text(await client.call_tool("memory_list", {}))
        assert "Tier locking" in listed

        note_id = store.list_notes()[0].id
        assert note_id in text(
            await client.call_tool("memory_delete", {"note_id": note_id})
        )
        assert "no notes" in text(await client.call_tool("memory_list", {}))


async def test_a_second_model_reads_what_the_first_wrote(tmp_path: Path) -> None:
    async with session(MemoryStore(tmp_path)) as writer:
        await writer.call_tool(
            "memory_write",
            {
                "project": "one-for-all",
                "title": "Push over HTTPS",
                "content": "SSH to GitHub is denied; use the https remote.",
                "tags": ["git"],
            },
        )

    # A different process, model and store instance over the same directory.
    async with session(MemoryStore(tmp_path)) as reader:
        found = text(
            await reader.call_tool(
                "memory_search", {"query": "github ssh", "project": "one-for-all"}
            )
        )
    assert "Push over HTTPS" in found


async def test_stdio_entry_point_serves_the_same_store(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "free_claude_code.memory", "--dir", str(tmp_path)],
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as c:
        await c.initialize()
        await c.call_tool(
            "memory_write", {"title": "stdio works", "content": "over a subprocess"}
        )
    assert [note.title for note in MemoryStore(tmp_path).list_notes()] == [
        "stdio works"
    ]
