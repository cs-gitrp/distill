# ADR-0023: Everybody who comes in is one `Who`, people sign in elsewhere, and Postgres keeps tenants apart

**Status:** accepted, 26 Dec 2026, before it is built · carries out PRD B1 and B2, TRD §7.21 and §10.1

## Context

Today a server knows its apps, its readers and one approver by keys in its settings. That does for one team that sets up
its own server. It can't say which person approved, can't take a key back without a restart, and gives a customer no way
in. The screens that come next need it: the first connection, the approver's screen, the trace of a run. So do the MCP
server's sign-in and every rule per tenant.

What must hold: nobody ever sees or changes something of another tenant, only a person approves, and the way of a
request to its model never waits for a database.

## Decision

**One question at every door.** A request's key or its session becomes a `Who`: a tenant, one app or all of the tenant's,
a person if there is one, and rights. Every endpoint names the right it needs, and nothing else decides.

| Right | What it lets do | A key can have it | Roles that have it |
|---|---|---|---|
| `call` | Model calls, outcomes and imports of one app; deletions, which reach all of the tenant's apps | Yes, the app's own key | none |
| `read` | Runs, board, slices, cards | Yes | viewer, engineer, approver, owner |
| `run` | Roll back, stop, start work that costs hours | Yes | engineer, owner |
| `approve` | Start a rollout | **No.** Only a person's session, signed in within the last 15 minutes | approver |
| `own` | Apps, keys, people, roles, budgets, deleting everything of an app | No | owner |

- A person can have several roles. An owner isn't an approver by being the owner. They can make themselves one, and that
  is written down.
- **An app's key can roll its own tasks back,** as today: going back to the original must never wait for a person.
- **An approval is a row** with the person, the time and the hash of the card, written before the rollout moves. No row,
  no start.
- What belongs to another tenant gets the same 404 as what doesn't exist.

**People sign in with an account they have.** OpenID Connect (code flow with PKCE) at whatever provider the server is
set up for. We keep no passwords. Afterwards the browser has a random session id in a `__Host-` cookie (`HttpOnly`,
`Secure`, `SameSite=Lax`), and we keep its hash. A session ends after 12 idle hours, after 7 days, on signing out, and
when somebody loses a role. A change through a session has to come from our own address (`Origin`) and be JSON.

**The signed-in pages come from the same address as the API,** so the cookie is never a third party's. GitHub Pages only
has the public ones.

**Postgres, with row-level security, and only for this.** Tenants, people, roles, apps, keys, sessions, approvals and an
audit log that can only be added to. The server connects as a role that owns no table, and every transaction says for
which tenant it is. A query that forgets to say so finds nothing. The few questions that come before a tenant is known
(whose key, session or invitation is this?) are functions in the database that answer exactly that. Traces stay where
they are (ADR-0003).

**The hot path looks in memory.** Keys are read at the start and again every few seconds; a key taken back in the same
process is gone at once, and in another one within 10 seconds. When the database is away, known keys go on working and
nothing can be changed.

**A provider's key doesn't have to be given to us.** An app made on the web keeps sending its provider's key where it
always did (`Authorization`), and ours in `x-distill-key`. We pass theirs on and store it nowhere. So there is no box of
customers' keys to steal, and taking Distill out again is deleting a line. Apps set up in the server's settings go on as
they are.

**Without a database nothing changes.** `DISTILL_APPS`, `DISTILL_READERS` and `DISTILL_APPROVER_KEY` work as today. Once
accounts are set up, the approver's key is refused: two ways to approve would be one too many.

## Proof

- **Every door, tried by everybody.** A test takes all routes from the running app and tries each with every kind of
  caller: no key, a wrong one, one taken back, every right, every role, and the same of another tenant. A new route
  without an entry in that table fails the test.
- **The database alone.** The same with the checks in Python taken out: row-level security has to hold by itself.
- Approving with a key, an old session, a session of somebody who lost the role, or another tenant's card doesn't start
  anything, and leaves a line in the audit log.

## Alternatives

| Option | Why not |
|---|---|
| Clerk, Auth0, Supabase Auth | Less to write. But then a customer's people live at another company, on a free plan that can change, and self-hosting needs an account there. Any of them can still be the OpenID provider |
| Keycloak beside every server | Right for big companies, and it works as the provider here. 500 MB of memory is too much for the free host |
| Tokens (JWT) instead of sessions | Nothing to look up, but a role that was taken away goes on working until the token ends |
| SQLite next to the trace store | One file less to host. It has no row-level security, and the free host's disk is wiped at every restart |
| Rights in OPA | Five rights and four roles are a table. Rules a tenant writes itself can go there later |
| Store providers' keys encrypted | Needed for apps that can't send a second header. Later, with a vault |

## Consequences

- The free prototype needs a free Postgres (Neon or Supabase) and an OpenID client. Both are Chandan's accounts. Until
  then the public server runs without accounts, and this is tested in GitHub Actions against a real Postgres and a small
  provider of our own.
- Emails of people who sign in are kept, to invite them and to show who approved. They are account data, apart from the
  traces, and go when the person is removed; the audit log keeps a number.
- OAuth for the MCP server (A6) can be built on this, and isn't yet.
