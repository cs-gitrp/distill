# Distill in a chat client

Ask Claude or an IDE how your distilled agent is doing. This is an MCP server (spec 2026-07-28, and the older
revisions) in front of a running Distill server. It looks, and it can roll back. It can't approve or start anything.

| Tool | Needs | Says |
|---|---|---|
| `check_health` | either key | whether Distill answers and records, and what it lost |
| `list_slices` | app's key | your small models: stage, share of requests, what the next step waits for, every move and why |
| `get_board` | reading key | your jobs by bill, and what stands in the way of a small model for each |
| `list_runs`, `get_run` | reading key | recorded runs, call by call. What was said only with `with_text` |
| `rollback` | app's key | takes a small model out of use, for one task or for every one |

Prompts: `weekly-review` and `why-did-this-roll-back`.

**Two keys, because Distill has two.** The reading key (`DISTILL_READERS` on the Distill server) opens what was
recorded. The app's own key, the one your app calls models with, shows its small models and rolls them back. Give one or
both; a tool without its key says which is missing.

## For yourself (stdio)

Your chat client starts it. Once, in `backend/`: `uv sync --all-packages`. Then, for Claude Desktop, in
`claude_desktop_config.json` (Settings, Developer, Edit Config):

```json
{
  "mcpServers": {
    "distill": {
      "command": "uv",
      "args": ["--directory", "/path/to/distill/backend", "run", "--no-sync", "distill-mcp"],
      "env": {
        "DISTILL_URL": "https://distill.example.com",
        "DISTILL_READING_KEY": "...",
        "DISTILL_APP_KEY": "..."
      }
    }
  }
}
```

For Claude Code:

```bash
claude mcp add --transport stdio --env DISTILL_URL=https://distill.example.com --env DISTILL_READING_KEY=... \
  --env DISTILL_APP_KEY=... distill -- uv --directory /path/to/distill/backend run --no-sync distill-mcp
```

The keys then stand in that client's settings file, readable by whoever can read your files.

## For several people (HTTP)

```bash
DISTILL_URL=https://distill.example.com uv run --no-sync distill-mcp http   # http://127.0.0.1:8765/mcp
```

It holds no key. Every request brings its own, and without a sound one gets a 401:

```bash
claude mcp add --transport http distill http://127.0.0.1:8765/mcp \
  --header "Authorization: Bearer <reading key>" --header "X-Distill-App-Key: <app's key>"
```

It listens on this machine only. To be reached from outside it needs https in front of it, `--host`, and its outside
name in `DISTILL_MCP_HOSTS`; requests for any other name are refused.

## What it can't do

- **Approve or start a rollout.** A person does that on the Distill server, with a key this server never has.
- **Say what was saved, start a distillation, or show an experiment or an evidence card.** Distill has no such numbers
  or no way to ask for them yet. What isn't known is called "not known", never 0.
- **Sign you in.** There is no OAuth yet, so a client has to be able to send a header or to start a program. ChatGPT
  can't, and claude.ai sends headers only for some organisations (a beta, Dec 2026). See `adr/0021`.
- **Keep your chat client from believing what it reads.** What people typed is marked as recorded text and cut to a
  length, and personal details were replaced before it was stored. A model can still fall for text in it. Keep the
  client's question before `rollback` switched on, and leave the app's key out if you only want to look.
- **Answer without limit.** 60 questions a minute for each key. `rollback` isn't counted.
