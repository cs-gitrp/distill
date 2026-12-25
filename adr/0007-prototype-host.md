# ADR-0007: Where the prototype runs

**Status:** accepted by Chandan, 24 Dec 2026 · running at https://cs-hug-distill.hf.space (`/v1/health`)

## Context

The plan put the gateway, API, Temporal and the CPU student in one free Hugging Face Docker Space. Hugging Face now asks
for a PRO subscription to create Docker or Gradio Spaces
([docs](https://huggingface.co/docs/hub/spaces-overview), read 24 Dec 2026; our own request was refused with the same
message). A free account may still host two ZeroGPU Gradio Spaces, and this account already has two Gradio Spaces.

The prototype needs about 3 GB of memory (a 2B student in 4-bit, Temporal at about 150 MB, the gateway and store at
about 350 MB), streaming HTTP, and no card on file.

## Options

| Option | Cost | Fits everything | Catch |
|---|---|---|---|
| Reuse the account's existing Docker Space (an old demo) | ₹0 | 16 GB, 2 CPUs | That demo goes away. It held only Hugging Face's starter template. Rebuilt on 24 Dec 2026: still free (cpu-basic) |
| Hugging Face PRO | $9 a month | yes | Breaks the ₹0 rule |
| Render free | ₹0 | no: 512 MB, 0.1 CPU | Sleeps after 15 minutes; the student needs another home |
| Lightning free Studio | ₹0 | 16 GB | Restarts every 4 hours; fine for a demo, not for DocuMind's traffic |
| GitHub Codespaces | ₹0 within the monthly quota | yes | Runs only while opened |

## Decision

Reuse the existing Docker Space, renamed to `cs-hug/distill`. Its files are in `deploy/space/`: the image checks out one
pinned commit of this repository. No app is set up on it yet, so it refuses every call but the health check.

Limits to design around: 2 CPUs and 16 GB; it sleeps after 48 hours without a visit; its disk is wiped on a restart, so
the trace store needs a place of its own before real records go there.

If that becomes a snapshot of the store, its list of deleted users, conversations and documents (`blocked`) must be kept
apart from the snapshots and applied every time the store opens, before anything is read from it. A restored copy is
only as current as its own list, and would bring deleted records back.
