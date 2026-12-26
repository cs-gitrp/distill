# ADR-0003: Trace store

**Status:** accepted for design, 24 Dec 2026 · prototype engine: DuckDB, decided by spike C on 24 Dec 2026

## Context

Distill writes every call and reads in large scans (mining, FinOps, dataset builds). DocuMind already sends traces to
Langfuse, which runs on ClickHouse and is MIT at its core (ClickHouse acquired Langfuse, Jan 2026:
https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability).

## Decision

- **Production:** ClickHouse owned by Distill, with its own schema (TRD §10.2), row policies per tenant, TTL per
  retention. Redpanda buffers writes.
- **Prototype:** DuckDB, same column names, snapshotted to a private HF dataset. Where it runs: ADR-0007.
- **Langfuse:** an import source (C5) and the observability UI for Distill's own Engineer; **not** the primary store,
  because Distill needs scrubbed training text, surrogate columns, lineage and deletion semantics that Langfuse's schema
  doesn't own, and must not depend on another product's internals.

## Consequences

One more database to run in production; a driver layer with tests on both engines (PLAN day 59).

## Evidence (spike C)

Measured 24 Dec 2026 on GitHub Actions runners, [results file](../results/2026-12-24-spike-c.json); the rule was committed
first. 100,000 request rows and 20,000 texts, written in batches of 100. Both engines gave the same answers.

| | DuckDB | chDB |
|---|---|---|
| Median read, 4 queries | 7.54 ms | 4.51 ms |
| All writes | 5.2 s | 2.5 s |
| Slowest 1% of text batches | 88.6 ms | 4.49 ms |
| Memory | 350 MB | 568 MB |

chDB is the faster engine here, but its reads are 1.7x faster and the rule asked for 2x, so DuckDB stays: it also
runs on the Windows development PC. DuckDB keeps deleted text inside its file, so the store rewrites the file after every
deletion (`TraceStore._compact`).

## As built

The store has its own small schema instead of ClickHouse's column names, and no snapshot yet (TRD §7.5).
