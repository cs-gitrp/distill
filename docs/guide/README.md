# Connecting an app to Distill

For people whose app calls a language model through an OpenAI-style API. You change the address and the key, say which calls
belong together, and Distill can start to find out which of them a small model could answer.

**Before you begin:** the code is here to be read. Using it needs a word from its owner first ([LICENSE](../../LICENSE)).

## Let your coding agent do it

[`skills/connect-distill`](../../skills/connect-distill/SKILL.md) is a guide written for coding agents. Copy that folder to where
yours looks for skills (for Claude Code, `.claude/skills/` in your repo), then ask it to "connect this app to Distill". It
reads your app first, and tells you at the end what it couldn't try.

## Do it yourself

The same pages are meant to be read by people too:

| I want to | Read |
|---|---|
| connect a Python app | [python.md](../../skills/connect-distill/references/python.md) |
| connect a TypeScript or JavaScript server | [typescript.md](../../skills/connect-distill/references/typescript.md) |
| connect anything else, with four headers | [by-hand.md](../../skills/connect-distill/references/by-hand.md) |
| try it on my own machine first | [server.md](../../skills/connect-distill/references/server.md) |
| bring in the calls from before | [history.md](../../skills/connect-distill/references/history.md) |
| send spans I have already (OpenTelemetry) | [TRD §7.21](../product/TRD.md) |
| look at runs from a chat client (MCP) | [backend/mcp](../../backend/mcp/README.md) |
| run a server for real | [deploy](../../deploy/README.md) |

## What it does to your app

- **When Distill is down,** the SDKs call your provider directly. By hand, that part is yours to write.
- **When you take it out again,** unset `DISTILL_URL`. The code can stay.
- **What it keeps:** counts and timings of every call. Text only when the call names its user, its conversation and its
  documents, because otherwise nobody could find it to delete it. Personal details are taken out before it is stored, nothing
  stays longer than 90 days, and a private call leaves nothing at all.
- **What it changes about the answers:** nothing, until a person approves a small model for one kind of task, on the
  evidence of an exam.
