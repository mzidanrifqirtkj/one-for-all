# Shared project memory (MCP)

Long-term notes that survive a model switch. Any harness that speaks MCP reads and
writes the same files, so a decision made while running one model is still visible
when the router sends the next turn to another.

Independent of auto routing: it works the same whether `MODEL` is `auto` or a fixed
model name.

## Storage

```
~/.fcc/memory/
├── .index.sqlite            # derived FTS5 index, safe to delete
└── <project>/
    ├── 3f9c1a2b40-tier-locking.md
    └── e7b2c4d10a-git-remote.md
```

- One directory per project. The tool default is `default`; pass `project` to scope.
- Each note is a plain markdown file with a small frontmatter header:

```
---
id: 3f9c1a2b40
title: Tier locking
tags: routing, decision
created: 2026-02-11T09:24:05+00:00
---

A turn only escalates, never de-escalates.
```

- Edit, `git init`, sync, or delete files by hand. The next tool call notices the
  mtime/size change and re-indexes them.
- `.index.sqlite` is rebuilt on demand. Delete it any time; nothing is lost.

Override the directory with `FCC_MEMORY_DIR` (or `fcc-memory --dir <path>`).

## Tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `memory_search` | `query`, `project?` | Matching notes with their body text |
| `memory_write` | `title`, `content`, `tags?`, `project?` | The new note id |
| `memory_list` | `project?` | One line per note |
| `memory_delete` | `note_id` | Confirmation |

Search is FTS5 (`porter unicode61`) over title, body and tags, ranked by bm25 with
title weighted highest. Query tokens are quoted and OR-joined, so arbitrary text
cannot break the query.

## Register the server

The command is `fcc-memory` (installed with FCC). It speaks MCP over stdio.

Claude Code:

```bash
claude mcp add fcc-memory -- fcc-memory
```

opencode:

```bash
opencode mcp add fcc-memory -- fcc-memory
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers."fcc-memory"]
command = "fcc-memory"
```

Run it by module if the console script is not on PATH:

```bash
python -m free_claude_code.memory
```

Verify:

```bash
claude mcp list        # or: opencode mcp list
```

## Tell the agent when to use it

Paste this into `CLAUDE.md` (or `AGENTS.md`) so every model behaves the same:

<!-- BEGIN fcc-memory snippet -->
```markdown
## Project memory

Use the `fcc-memory` MCP server whenever you work in this repository.

- At the start of a task, call `memory_search` with the area you are about to
  change (for example `routing`, `billing`, `auth`). Search again before you ask
  the user something the project may already have answered.
- Before you finish, call `memory_write` for each of:
  - a decision and the reason behind it;
  - a convention the code does not state on its own;
  - a gotcha that cost you a debugging cycle.
- Write one durable note per item. Do not log progress, restate the diff, or
  duplicate an existing note; search first.
- Use the repository name as `project`. Add `tags` for the subsystem.
```
<!-- END fcc-memory snippet -->

The same block lives in [`docs/memory-snippet.md`](memory-snippet.md).

## Back up and inspect

Everything durable is markdown:

```bash
ls -R ~/.fcc/memory
cat ~/.fcc/memory/<project>/*.md
```

Back up by copying, tarring, or `git init` inside the directory:

```bash
tar -czf fcc-memory-$(date +%F).tar.gz -C ~/.fcc memory
cd ~/.fcc/memory && git init && git add -A && git commit -m "memory snapshot"
```

To restore, copy the markdown back and delete `.index.sqlite` (or just start the
server; stale rows are pruned automatically).

## Limits

- No embeddings and no semantic search in v1: FTS5 keyword matching only.
- No deduplication: `memory_write` always creates a new note.
- No cross-project search: `project` scopes every read.
- Deleting `.index.sqlite` while a tool call is running may surface a transient
  SQLite error; retry the call.
