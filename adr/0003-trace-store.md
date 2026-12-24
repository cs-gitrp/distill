# ADR-0003: Trace store

**Status:** accepted for design, 24 Dec 2026 · prototype engine decided by Phase 0 spike C

## Context

Distill writes every call and reads in large scans (mining, FinOps, dataset builds). DocuMind already sends traces to
Langfuse, which runs on ClickHouse and is MIT at its core (ClickHouse acquired Langfuse, Jan 2026:
https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability).

## Decision

- **Production:** ClickHouse owned by Distill, with its own schema (TRD §10.2), row policies per tenant, TTL per
  retention. Redpanda buffers writes.
- **Prototype:** DuckDB + Parquet (or chDB) inside the CPU Space, same column names, snapshotted to a private HF dataset.
- **Langfuse:** an import source (C5) and the observability UI for Distill's own Engineer; **not** the primary store,
  because Distill needs scrubbed training text, surrogate columns, lineage and deletion semantics that Langfuse's schema
  doesn't own, and must not depend on another product's internals.

## Consequences

One more database to run in production; a driver layer with tests on both engines (PLAN day 59).
