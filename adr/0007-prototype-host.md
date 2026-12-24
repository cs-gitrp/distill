# ADR-0007: Where the prototype runs

**Status:** proposed, 24 Dec 2026 · needs Chandan's decision before anything is hosted (PLAN day 14)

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
| Reuse the account's existing Docker Space (an old demo) | ₹0 | 16 GB, 2 CPUs | That demo goes away; whether an existing Space stays free after a rebuild is untested |
| Hugging Face PRO | $9 a month | yes | Breaks the ₹0 rule |
| Render free | ₹0 | no: 512 MB, 0.1 CPU | Sleeps after 15 minutes; the student needs another home |
| Lightning free Studio | ₹0 | 16 GB | Restarts every 4 hours; fine for a demo, not for DocuMind's traffic |
| GitHub Codespaces | ₹0 within the monthly quota | yes | Runs only while opened |

## Recommendation

Reuse the existing Docker Space if Chandan agrees to retire the old demo. Until then, everything runs on the development
PC, GitHub Actions and Kaggle, and no code depends on the host.
