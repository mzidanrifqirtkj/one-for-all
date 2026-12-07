# fcc-memory snippet

Copy the block below into `CLAUDE.md`, `AGENTS.md`, or any harness instruction
file. It tells the agent when to read and when to write shared project memory.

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

Setup details: [memory-mcp.md](memory-mcp.md).
