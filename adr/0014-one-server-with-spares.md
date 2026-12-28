# ADR-0014: One server that records, spares that only pass on, and a front that chooses

**Status:** accepted, 26 Dec 2026 · numbers from `results/2026-12-26-chaos.json` and
`results/2026-12-26-gateway-overhead.json`

## Context

The server is one process: it passes requests on, records them in a DuckDB file, scrubs them, and decides about
rollouts. DuckDB lets one process write. So there can be no second copy, and every restart, update or crash of that
process would be an outage for every customer, whose own model is working fine. That breaks the first rule of the
product: no request may fail because of Distill.

## Decision

The chart in `deploy/helm/distill` installs three parts:

| Part | How many | What it does |
|---|---|---|
| server | exactly 1 (StatefulSet) | Everything. It has the disk, the small models, the answer cache and the approver's key |
| spare | 2 or more | The same image without a store, small models or cache: it passes a request to the customer's own model and records nothing |
| front (nginx) | 2 or more | Sends each request to the server; to a spare when the server can't be reached, is not ready, or has 100 requests open, 75 of them from the same app |

- **A request whose server dies before the first byte of an answer is sent again, to a spare.** The provider may work,
  and bill, twice. The customer gets an answer. A stream that has begun can't be continued by anyone.
- **Orders, records and `/v1/health` go only to the server:** `/v1/forget`, `/v1/slices`, `/v1/runs`, `/v1/board`,
  `/v1/ingest` and the registry's. A spare would say "done" to a stop that stopped nothing. While the server is away they get a 503 that says to send it
  again. A spare has no cache for the same reason: a deletion would not reach it.
- **Never two servers.** The old one is gone before the new one starts. With an overlap the new one would wait 30 s for
  the file, give up and record nothing until its next restart, and it could miss a rollback the old one made in its last
  moments.
- **Probes ask only whether the process answers.** A store that is full or broken is no reason to stop a gateway that
  works. A server that hangs gets nothing new after about four seconds and is killed after about 25, without being asked
  to stop first: with the pod's usual grace it would have stayed for three more minutes. The spares' probes are
  patient. With strict ones, 8,497 of 21,086 requests were refused under far too much load, most likely because busy
  spares were sent away and nobody stood behind them.
- **A new connection for each request from the front.** nginx keeps them open by default since 1.29.7, and an open one
  still leads to a server that hangs or a machine that is gone.
- **The image** is distroless: no shell, package manager or compiler, not root, read-only disk, bases pinned by digest,
  packages by hash. Two flavours, because finding names needs a model: `counts` (272 MB, answers 1.3 s after its start)
  and `text` (2.6 GB, 8.6 s).

## What customers see, measured

One GitHub Actions machine, one kind node, about 29 requests a second, 15 faults one after the other. "Failed" means
anything but exactly the bytes the model gave for that request, or more than 5 s later than the model took. The same
calls straight to the stand-in provider never failed (0 of 1,700).

| Taken away | Front: failed of asked | Front, with the OpenAI library | Server alone: failed of asked | ... and nobody was answered for | Not recorded: of the server's answers, and those of a spare |
|---|---|---|---|---|---|
| Nothing is wrong | 0 of 406 | 0 of 51 | 0 of 127 | never | 0 of 635, 0 |
| The store's disk is full | 0 of 402 | 0 of 50 | 0 of 126 | never | 494 of 628, 0 |
| The store's disk doesn't answer, and a model is stopped by hand | 0 of 534 | 0 of 67 | 0 of 167 | never | 0 of 835, 0 |
| The scrubber is killed | 0 of 311 | 0 of 39 | 0 of 97 | never | 0 of 486, 0 |
| The alert room is gone, and a model is stopped by hand | 0 of 449 | 0 of 56 | 0 of 140 | never | 0 of 701, 0 |
| The provider takes 8 seconds | 0 of 534 | 0 of 67 | 0 of 167 | never | 0 of 772, 63 |
| A student talks nonsense | 0 of 100 | 0 of 12 | 0 of 31 | never | 0 of 155, 0 |
| A student is dead | 0 of 342 | 0 of 43 | 0 of 107 | never | 0 of 535, 0 |
| A student can't be reached: every packet is lost | 0 of 291 | 0 of 36 | 0 of 91 | never | 0 of 454, 0 |
| The server's process is killed | 0 of 292 (+2 cut off) | 0 of 37 | 35 of 92 (+1 cut off) | 6.2 s | 0 of 138, 270 |
| The server's pod is deleted without notice | 0 of 321 | 0 of 40 | 35 of 100 | 6.4 s | 0 of 218, 236 |
| The server hangs | 10 of 716 | 1 of 90 | 153 of 224 | 29.8 s | 0 of 214, 683 |
| Every packet to and from the server is lost | 3 of 468 | 0 of 58 | 81 of 146 | 16.0 s | 0 of 235, 379 |
| One of the two front pods is killed | 0 of 412 (+1 cut off) | 0 of 51 | 0 of 128 | never | 0 of 641, 0 |
| Everything is updated at once | 0 of 570 | 0 of 72 | 106 of 178 | 21.2 s | 0 of 243, 500 |
| The store's disk breaks, and a person repairs it | 0 of 651 | 0 of 81 | 38 of 204 | 7.0 s | 537 of 731, 234 |

The columns "server alone" show the same server without front and spares: what one pod can do.

- **The server hangs** is the one that hurts: what arrives in the first seconds waits about 25 s, until it is killed.
  After that the spares answer. Ten such requests are the lucky end: the four runs before had 57 to 81, in the first
  3.5 to 5 s. The bar is that nothing fails that was asked more than 10 s after the start of the hang.
- **A front pod that is killed** cut off one stream here. In the four runs before, one to five other requests without
  retries failed too. The OpenAI library's retries hid them all.
- Recording came back by itself after every fault, the slowest after 7.6 s, and after 67 s on a slow machine that had a
  queue of texts. Every record that was in the file before a fault was there after it. After the broken disk a person
  had to attach it again. A full or broken disk loses the records of that time; a disk that only hangs loses none.
- Every rollout stood where it should after every fault. A model that talks nonsense, is dead or can't be reached was
  rolled back within 4.0 s.
- An alert is tried for 22 s and then only logged: a rollback during a longer outage of the alert room is not heard of.

The suite was shown a real bug: the rollouts' diary writing to a hanging disk inside the event loop, which this work had
found and fixed. With it back in the code, 56 of 1,484 requests through the front failed in that phase and in no other
that the bar covers ([run](https://github.com/cs-gitrp/distill/actions/runs/51909065134)).

## What the server costs, measured

Added at the front, against the same calls straight to the provider. The bar is p99 under 15 ms with nothing failed.

| Requests a second | Model takes | Added in the last run, p50 / p95 / p99 | p99 in all runs | Bar met |
|---|---|---|---|---|
| 50 | 0.05 s | 3.3 / 3.6 / 4.4 ms | 2.9 to 5.7 ms | 9 of 9 |
| 200 | 0.05 s | 4.0 / 6.5 / 51 ms | six from 9.4 to 13.8 ms; 51 ms; on the slowest type of machine 9 s, and 55 s with 44 failed | 6 of 9 |
| 100 | 5 s | 6.7 / 12 / 116 ms | 14 to 222 ms | 1 of 7 |
| 1,000 | 0.05 s | 1 / 25 / 42 s, and 36 failed | 6 to 47 s, 0 to 8,497 failed | 0 of 9 |

- **One server is good for 100 to 200 requests a second, depending on the machine.** At 50 a second each takes
  3.6 to 8.2 ms of processor time. On the slowest type we were given (EPYC 7763) one server could not keep up with 200.
  The 51 ms are from a slow machine of a type that managed 10 to 13 ms three times before. The code was no slower: both
  versions took the same time when run in turns on our PC.
- **1,000 a second is missed by far,** and this machine can't show more: with everything on it, it is 80 to 90% busy,
  and even the provider's own answers come late. ADR-0004 asks for profiling and fixes before the gateway is written in
  another language. What the profile says, on our own PC: the store writes each record with statements of its own (2.1
  ms of processor time each; one statement for a hundred records took 0.3), and the HTTP client's connection pool goes
  through every open connection for each request (0.2 ms with 10 open, 4.4 ms with 200, under the profiler). The second
  is fixed only in part ([below](#one-app-may-not-hold-up-the-others)), the first since 28 Dec
  ([below](#a-call-is-recorded-before-its-text-is-scrubbed)).
- **With models that take 5 s the bar is missed as well,** because hundreds of requests are open. So the front gives the
  server only 100 at once (`front.serverTakes`), and the rest to the spares. Why so few: with 300, the last in line on
  the slowest machine waited over 5 s at 200 a second, and on our own PC a full server let them wait 8.4 s with 300 open
  and 3.7 s with 100. In the cluster, 100 has not met a machine that slow yet, and for slow models it was no better
  than 300 (116 ms against 14 to 49).
- **The price of that limit is records.** With models that take 5 s, what exceeds 20 requests a second is answered and
  not recorded. Raise it by 100 for every second the models take. Each request a spare answers leaves a line in its log,
  so they can be counted.
- One scrubber takes 1.6 to 2.9 records with text a second, depending on the machine. More than that waits, up to 2,000
  texts; then the oldest go, and their calls keep their counts.

## One app may not hold up the others

These runs had one app. A reviewer then tried two, with a provider that hangs for one of them. Each app already had
connections of its own, and the other one still waited 4.2 s (p50): calls over the limit of 1,000 stood in line, and for
each of them the HTTP library goes through all connections in the one thread that serves everybody. What changed, with
the times of the same scripts on our own PC (they are not a results file):

| What one app does | What the others noticed, or it cost | Now |
|---|---|---|
| Its provider hangs, 1,000 calls are open, 20 more come each second | The other app waits 4.2 s | 4 ms. There is no line: call 1,001 gets a 503 |
| Its callers hang up before the answer starts | The place stays taken until the provider answers; the server took 12 s to stop | Free at once; 2.6 s |
| It sends 20 MB in one request | 41 MB of memory; 17 MB of token ids took 135 | 21 and 18 MB, and all bodies together at most 400 MB, half of it for one app |
| It fills the 100 places at the front | Every other app goes to a spare, unrecorded | It gets 75; what is over goes to a spare |

Calls that end with a 499, 502 or 504 are recorded now, so a provider's bad hour can be seen. The rows of overhead and
chaos above are from before this change; both are measured again before it is released, and the chaos suite then has a
second app whose provider hangs ([bars](../evals/bars/2026-12-26-phase7-neighbour.json)).

## A call is recorded before its text is scrubbed

**Added 28 Dec 2026.** A record used to be written once, when its text had been scrubbed, and all records stood in one
line. So four long texts a second were enough to hold up the counts of everybody, and a server that was killed took all
that waited with it. Now there are two writers:

- **The counts of a call are written as soon as it is over,** with the reason "not scrubbed yet" where its text belongs.
  Up to 100 calls go in at once, with one statement for each table. The name of the run is needed for that, so the
  stitcher has a process of its own and doesn't wait for the scrubber either.
- **The text follows when it is scrubbed,** and only into a record that is still there and still waits for it. So one
  that was deleted meanwhile stays gone, and its text isn't even looked at.
- **When there is too much, texts go first,** the oldest before the others. A whole record is lost only when the store
  itself stands still.
- **A stop** writes all counts and gives the texts 45 s. What is left says "not scrubbed in time" from an hour on. So
  whoever stops the server has to wait a minute for it: the chart does, `docker stop` needs `-t 60`.

Reviewers who tried to break it lost no deletion and found no raw text on disk, but they found this, and it is fixed:

- **One line of 200 underscores, as in any form, held up everybody's counts for eight seconds,** and 450 would have been
  three minutes: a pattern of the stitcher tried every way to split them. It can't any more, and the stitcher now has 10 s
  for a call instead of three minutes. A call it gives up on is recorded by itself.
- **Three calls in a row that the store refuses** (a model called `"\ud800"`) threw away the rest of their batch, other
  apps' calls too. Such a name is repaired now, and the recorder only gives up on a store that also takes its time.
- **A job whose texts all wait** was told apart from one of which only counts are kept: the board says `text_waits`.

What stays: **long prompts still take their turn.** The stitcher needs up to 0.6 s for one of 95 KB, on our PC, and the
counts of the calls behind it wait for that. Ten of those a second are more than it can do. And when there is no room and a
text goes before its counts were written, its run is lost with it: that call says "too much at once" and stands alone.

The same script against both versions, on our own PC (it is not a results file; two runs each):

| Load | | Before | Now |
|---|---|---|---|
| 50 calls a second, counts only | processor time of the server for each | 7.7 and 8.5 ms | 3.8 and 6.2 ms |
| 150 calls a second, counts only | the same | 6.3 and 6.8 ms | 2.4 and 3.1 ms |
| 50 a second with counts, 4 with text that takes 0.4 s to scrub, for 30 s | records not written yet at the end, of 1,620 | 822 and 870 | 0 and 3 |

The texts themselves are no faster: there is one scrubber. They can't wait on a disk, because nothing raw is ever
written there. The numbers of the cluster above are from before this change and are measured again before its release.

## Options for the layout

| Option | Why not |
|---|---|
| The server alone, replaced on update | An outage at every update: 21 s here, 6 s after a crash |
| Two servers with an overlap | See "never two servers" |
| Split the gateway from the recorder in code | Better, and the next step (below). It changes the server's inside while other changes to it are under way |
| ClickHouse or Postgres instead of DuckDB | Solves the one writer, not the scrubber or the rollouts, and adds a database to run. Planned for when one machine isn't enough |
| HAProxy as the front | Has active health checks, which nginx's free version lacks, but it sends a request again only if the whole of it fits in one buffer (16 KB by default); chats with documents are larger |
| Envoy as the front | Can do both. More to configure and to explain. Worth it if the first seconds of a hanging server matter |

## Options for breaking things

Chaos Mesh was the plan. Its disk faults stop the process with ptrace and move its open files to a filesystem of its
own, from a privileged daemon; its documentation warns that this may damage data. A result could then be the tool's
doing. Plain Linux gives the real thing: the store sits on an ext4 disk made with device-mapper over a file, which can
be filled (`ENOSPC`), frozen (every call hangs) and broken (`EIO`, then read-only) by the kernel's own code. The rest is
`kill -9`, `kill -STOP`, a dropped route and `kubectl`. The suite is one Python file and needs nothing installed in the
cluster. Chaos Mesh would earn its place with many nodes or a schedule of random faults.

## Limits, and what would close them

- **While the server is away nothing is recorded and no small model answers.** A split closes this: small gateways
  that hand records to one recorder through a queue on disk, and read who answers what from a file the control part
  publishes. An update of the gateway then costs nothing, records wait instead of being lost, and more than one
  processor can work. This is the proposal for the next phase.
- **Texts that wait in memory die with the server.** Before 28 Dec whole records did: on a slow machine a server that was
  killed took 71 of its last three seconds along. Now their counts are in the file, and what is lost is the text.
- **The first seconds of a hanging server.** Nobody can tell it from a model that thinks for long.
- **A server that answers wrongly is not noticed.** The front sends a request on when the server is silent or gone, not
  when it says 500: a provider may say that too.
- **A bug in the gateway's own code is in the spares too.** A request that kills the server is sent to a spare next.
- **One machine.** A lost node takes the server until Kubernetes gives it up, and the disk may be tied to that node. The
  spares go on; kind has one node, so this was not tried. TLS and the load balancer aren't here.
- **The scrubber shares the server's memory limit.** Since cgroup v2 Kubernetes kills all of a container's processes
  together when it runs out, so a scrubber that grows takes the gateway with it. The peak here was 2.9 GB.
