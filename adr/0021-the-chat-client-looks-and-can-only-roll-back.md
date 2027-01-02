# ADR-0021: A chat client asks with the caller's own two keys, and can only look or roll back

**Status:** accepted, 26 Dec 2026 · carries out TRD §9.5, §9.6 and §11.4 as far as the API goes · to be replaced in
part when there are accounts (B2)

## Context

People want to ask "how is my distilled agent doing?" where they already work. The one who reads the answer is a
language model, and it can act. Much of what it reads was written by strangers: the texts, but also run ids, task names
and model names. So the question is what it may do when it is talked into something, and whose data it may see.

The Distill API has two keys for one app. The reading key opens the board and the runs. The app's own key shows its
small models and rolls them back, and it also calls models on the app's bill and deletes records. A third key, the
approver's, starts a rollout. There are no accounts, so there is nobody to sign in.

The protocol makes OAuth optional. Where a server does support it, tokens must be issued for that very server, and
passing a caller's token on to another API is forbidden.

## Decision

A package of its own, `backend/mcp` (`distill_mcp`), that talks to the Distill server over HTTP like anybody else.

**What it can do**

- **Six tools: five look, one rolls back.** No tool, prompt or argument reaches `/v1/slices/start`: the client class has
  no function for it, and the approver's key is never asked for. If somebody sends it anyway, it opens nothing.
- **Rollback wants a named task or an explicit "every task"**, and refuses an argument it doesn't know. `dry_run=true`
  would otherwise be ignored and the rollback happen.
- **Rollback isn't counted against the limit.** A brake may not be refused because somebody looked too much. If its
  answer gets lost, the tool says that it isn't known whether it happened.
- **Only what the API really has.** Savings, starting a distillation, experiments and the evidence card are left out.

**Whose data**

- **The caller brings both keys with every request, and the server has none.** The reading key goes in
  `Authorization: Bearer`, where clients put a key; the app's key in `X-Distill-App-Key`. Two headers, because folding
  both into one would hide which is missing, and because looking should be possible without the power to roll back. For
  one person over stdio they come from the environment, as the protocol says.
- **Nothing is kept between requests:** no session, no cookie, no answer. So there is nothing to mix up between two
  callers. The HTTP server doesn't read keys from its environment, so it can't answer anybody with somebody else's.
- **Without a sound key there is only a 401,** also for the list of tools. Before that, a wrong Host or Origin is
  refused. The server's own counts (`check_health`) are for keys that the Distill server knows: it is asked first.

**What the model reads**

- **This server's own words first, then the recording behind a fence** with a mark nobody can know beforehand, on one
  line of JSON. Nothing recorded stands outside it, in a description or in an error message of ours.
- **Fields are listed one by one.** What the API adds later isn't shown until somebody decided so.
- **What was said is left out unless asked for.** Names and texts are cut and say so; characters nobody can see are
  replaced, and of the two that Hindi and emoji need, more than one in a row.
- **A share is a share of what the small model may answer.** Streamed requests always go to the original, also in
  production, and the tool says so. How many they are isn't counted yet.
- **Text only.** Structured output would be the same data a second time, without the fence.

## Alternatives

| Option | Why not |
|---|---|
| One key for the server, callers told apart by name | Then this server decides who sees what, and one mistake shows everything |
| Accept only the app's key | Nobody could look without being able to roll back, call models and delete |
| Publish OAuth metadata now | It would point to a sign-in that doesn't exist, and clients would try it |
| An `approve` tool that asks the person in the chat | The client answers for the person, and a client can be talked round (ADR-0005) |
| Resources next to the tools | The same data by a second way, which clients attach without asking |
| Call the control package directly | It would need the store and every app's settings, and skip the API's own checks |

## Consequences

- **The keys pass through, which is only allowed as long as there is no OAuth.** When accounts come (B2), it needs: an
  authorization server that takes Client ID Metadata Documents; RFC 9728 metadata here; tokens issued for this server
  and checked for it; two scopes, one to look and one to roll back; and an exchange for what the API takes, in place of
  passing on. Until then ChatGPT, which knows OAuth or no sign-in at all, can't connect, and claude.ai only where its
  beta for request headers is open (looked up 26 Dec 2026).
- **The app's key can do more than this server needs.** Whoever puts it in a chat client's settings puts model calls and
  deletions there too. A key that can only see and roll back small models would be better; that is a change in the API.
- **A fence is a hint, not a wall.** A model can still believe what it reads. What holds is that the worst it can do
  here is a rollback, which sends people back to the original model.
- The limit is counted in one process. Behind several, each counts for itself.
- The protocol project's suite covers the wire, not keys or words. `backend/mcp/tests` does that against the real API.
