# Distill: start here

You are building **Distill**, one of Chandan's six portfolio projects. Before any work:

1. Read `~/.claude/CONTEXT.md` (who Chandan is, how to talk, rules) and `~/.claude/state/distill.md` (where it stands,
   the mandate, what waits on him). Update that state page in place as things change.
2. The plan: `README.md`, `docs/product/` (`PRD.md`, `TRD.md`, `PLAN.md` with tick boxes and theoretical day numbers,
   `EVALS.md`, `DATA.md`, `DEFENSE.md`, `DESIGN.md`) and `adr/`. The shared platform (Meridian) is in
   `../_shared/PLATFORM.md` and `../_shared/PLATFORM-PLAN.md`; terms in `../_shared/GLOSSARY.md`.
3. Follow the `chandan-build` skill for building, testing and reporting, `chandan-design` for every frontend task, and
   `conventional-push` for commits (no Claude attribution). Commit locally all the time; one or two
   finished pieces a day go to `main` once tests pass; merge commits only; never change a commit's date.

Working rules:
- Build autonomously; the whole plan is open, each piece finished with its eval, screen and docs. Pre-register
  pass bars before results; never move a bar; never invent numbers.
- This PC is weak: no Docker, GT 730, 4 threads, keep 700 MB RAM free; heavy jobs through
  `bash /e/chandan/.tools/heavy.sh <command>`; Docker/Kubernetes work in GitHub Actions or Codespaces; GPU training on
  Kaggle (`--accelerator NvidiaTeslaT4`, ≤ 12 h/week for Distill, logged in `results/gpu-ledger.csv`).
- DocuMind integration changes go in `E:\chandan\documind\documind-backend` on their own branch, under DocuMind's rules
  (frozen-prompt test stays green); never touch other sessions' worktrees. CardioBot is shadow-only.
- Before ingesting any DocuMind trace, everything its privacy page promises must be in code: personal details removed
  before use, records filed under a code, kept at most 90 days, private-mode conversations never used, deletions honoured
  in every future training set, models trained on them never published.
- Commands and code rules: `AGENTS.md`. Repo layout and branching: `docs/product/PLAN.md` "Branching and release flow".
