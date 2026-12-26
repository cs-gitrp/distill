# ADR-0004: Gateway in Python, with a measured gate

**Status:** accepted, 24 Dec 2026

## Context

The gateway is on every request. Go or Rust would give lower overhead; Python matches the rest of the stack, the
shared platform and Chandan's ability to explain every line.

## Decision

Python (FastAPI, uvicorn, httpx with connection pools; HTTP/2 and orjson not needed so far), hot path kept tiny: auth
lookup, slice lookup, route decision (a pure function; an ONNX risk model is planned), stream pass-through,
fire-and-forget capture into a ring buffer.

**Gate:** if k6 on kind shows overhead p99 ≥ 15 ms at 1,000 RPS after profiling and fixes, the pass-through and capture
path is ported to Go (or an Envoy AI Gateway filter is evaluated), keeping the Python router as a sidecar. Recorded as a
new ADR if triggered.

## Consequences

Faster to build and explain; a clear, measured reason to change later instead of a guess now.

## First measurement (spike C, not the gate)

24 Dec 2026, one GitHub Actions runner that also ran the fake provider and the load, capture on,
[results file](../results/2026-12-24-spike-c.json). Time added by the gateway:

| Requests at once | p50 | p95 | p99 |
|---|---|---|---|
| 1 | 1.39 ms | 1.78 ms | 1.78 ms |
| 10 | 1.43 ms | 3.57 ms | 7.56 ms |

## The gate, first run

26 Dec 2026, on kind ([results](../results/2026-12-26-gateway-overhead.json)): missed. At 50 requests a second the gateway
adds 2.9 to 5.7 ms (p99), at 200 it stays under 15 ms in 6 runs of 9, at 1,000 it is far too slow. Python stays for now,
because the gate counts after profiling and fixes. The profile is made; what it points at first is the store, not the
language: each record is written with statements of its own (ADR-0014). Then the gate runs again.

The gate doesn't say how many apps there are. That one app whose provider hangs may not slow down another is a bar of its
own since ([P7.neighbour](../evals/bars/2026-12-26-phase7-neighbour.json)).
