# Calls from before Distill

A history helps Distill find out sooner which jobs a small model could take over. Bring one in only if its users were told
that their messages may be used so, and never one that a deletion couldn't find any more. If you can't say that, ask.

- **From Langfuse:** `python -m distill_sdk langfuse export.jsonl --out calls.jsonl`
- **From logs of your own:** one JSON object per line. `python -m distill_sdk import --help` and
  [TRD 11.1](https://github.com/cs-gitrp/distill/blob/main/docs/product/TRD.md) say what it holds. Give each line its `user`,
  `conversation` and `sources`: without them it is kept as counts.
- **Send it:** `DISTILL_API_KEY=... python -m distill_sdk import calls.jsonl --base-url https://distill.example.com`

It sends the oldest first, takes no call in twice, and can be run again after any trouble. At the end it names the lines that
were refused, and why. Text goes through the same scrubber as a live call.
