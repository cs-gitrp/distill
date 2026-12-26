# ADR-0005: Promotion needs a human; rollback never does

**Status:** accepted, 24 Dec 2026

## Context

Distill is an autonomous agent that changes which model serves a customer's users. A wrong promotion hurts real users;
a wrong rollback only costs money for a while.

## Decision

- Moving a slice from shadow to any live traffic requires an `approvals` row from a signed-in user with the approver
  role, whose `card_hash` equals the evidence card's hash. Checked in the route-writer (the only code that writes
  `slice_policies`), not in the UI.
- MCP, A2A, Slack and WebMCP can show cards and request approval; none can grant it.
- Later canary steps within the approved plan advance automatically if analysis passes.
- Rollback is always allowed, automatic on rule breach, and never waits for a human.
- Raising a hard-gate threshold needs the owner plus a second approver.

## Consequences

Slower promotions; a clear answer to "what stops your agent from doing something stupid?"; an audit trail per change.

## In the prototype (25 Dec 2026)

There is no sign-in yet, so the approver is whoever holds `DISTILL_APPROVER_KEY`. The server refuses to start if an app
holds the same key. `POST /v1/slices/start` takes that key and the exact hash of a card whose answer is `promote`; `POST
/v1/slices/rollback` takes the app's own key. Each move is written to `DISTILL_ROLLOUTS`: after a restart a rollout goes
on, a rollback stays, and a missing or damaged record means shadow. The free Space wipes its disk, so there every
restart means shadow.
