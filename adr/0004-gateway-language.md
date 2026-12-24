# ADR-0004: Gateway in Python, with a measured gate

**Status:** accepted, 24 Dec 2026

## Context

The gateway is on every request. Go or Rust would give lower overhead; Python matches the rest of the stack, the
shared platform and Chandan's ability to explain every line.

## Decision

Python (FastAPI, uvicorn, httpx with HTTP/2 pools, orjson), hot path kept tiny: auth lookup (cached), slice lookup
(cached), route decision (pure function + ONNX risk model), stream pass-through, fire-and-forget capture into a ring
buffer.

**Gate:** if k6 on kind shows overhead p99 ≥ 15 ms at 1,000 RPS after profiling and fixes, the pass-through and capture
path is ported to Go (or an Envoy AI Gateway filter is evaluated), keeping the Python router as a sidecar. Recorded as a
new ADR if triggered.

## Consequences

Faster to build and explain; a clear, measured reason to change later instead of a guess now.
