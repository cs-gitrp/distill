"""The gateway's write pattern and the miner's and FinOps' reads, on one engine."""

import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

import psutil

ROWS, TEXTS, BATCH = 100_000, 20_000, 100
engine = sys.argv[1]
random.seed(0)
folder = tempfile.mkdtemp()
WORDS = [f"word{i}" for i in range(5_000)]
TASKS = ["rewrite", "plan", "verify", "answer", "agent"]


def request(i):
    return (
        f"r{i}",
        "documind",
        random.choice(TASKS),
        1.8e9 + i,
        f"u{i % 500}",
        random.randint(50, 4000),
        random.randint(1, 800),
        random.random() * 2000,
    )


def text(i):
    return (f"r{i * 5}", " ".join(random.choices(WORDS, k=280)))


READS = [
    "SELECT task, count(*), sum(input_tokens), avg(total_ms) FROM requests GROUP BY task ORDER BY task",
    "SELECT user_code, count(*) AS n FROM requests WHERE started_at > 1800050000 GROUP BY user_code ORDER BY n DESC, user_code LIMIT 20",
    "SELECT count(*) FROM texts WHERE body LIKE '%word42 %'",
    "SELECT r.task, sum(length(t.body)) FROM requests r JOIN texts t ON t.request_id = r.request_id GROUP BY r.task ORDER BY r.task",
]
COLUMNS = ["request_id", "tenant", "task", "started_at", "user_code", "input_tokens", "output_tokens", "total_ms"]
start = time.perf_counter()
if engine == "duckdb":
    import duckdb

    db = duckdb.connect(f"{folder}/t.duckdb")
    db.execute(
        "CREATE TABLE requests (request_id VARCHAR, tenant VARCHAR, task VARCHAR, started_at DOUBLE, user_code VARCHAR,"
        " input_tokens INTEGER, output_tokens INTEGER, total_ms DOUBLE); CREATE TABLE texts (request_id VARCHAR, body VARCHAR)"
    )

    def write(table, rows):
        marks = "(" + ",".join("?" * len(rows[0])) + ")"
        db.execute(f"INSERT INTO {table} VALUES " + ",".join([marks] * len(rows)), [v for r in rows for v in r])

    def read(sql):
        return db.execute(sql).fetchall()
else:
    from chdb import session

    db = session.Session(f"{folder}/ch")
    db.query("CREATE DATABASE d")
    db.query(
        "CREATE TABLE d.requests (request_id String, tenant String, task LowCardinality(String), started_at Float64,"
        " user_code String, input_tokens Int32, output_tokens Int32, total_ms Float64) ENGINE = MergeTree ORDER BY (tenant, started_at)"
    )
    db.query("CREATE TABLE d.texts (request_id String, body String CODEC(ZSTD)) ENGINE = MergeTree ORDER BY request_id")

    def write(table, rows):
        names = COLUMNS if table == "requests" else ["request_id", "body"]
        lines = "\n".join(json.dumps(dict(zip(names, r, strict=True))) for r in rows)
        db.query(f"INSERT INTO d.{table} FORMAT JSONEachRow {lines}")

    def read(sql):
        sql = sql.replace("FROM requests", "FROM d.requests").replace("texts", "d.texts")
        return [list(r.values()) for r in map(json.loads, str(db.query(sql, "JSONEachRow")).splitlines())]


out = {"start_s": round(time.perf_counter() - start, 2)}
for table, make, total in (("requests", request, ROWS), ("texts", text, TEXTS)):
    batches = [[make(i) for i in range(n, n + BATCH)] for n in range(0, total, BATCH)]
    took = []
    for b in batches:
        t = time.perf_counter()
        write(table, b)
        took.append((time.perf_counter() - t) * 1000)
    out[f"write_{table}_batch_ms"] = {
        "p50": round(statistics.median(took), 2),
        "p99": round(statistics.quantiles(took, n=100)[98], 2),
    }
    out[f"write_{table}_s"] = round(sum(took) / 1000, 2)
reads = []
answers = []
for sql in READS:
    took = []
    for _ in range(7):
        t = time.perf_counter()
        rows = read(sql)
        took.append((time.perf_counter() - t) * 1000)
    reads.append(round(statistics.median(took), 2))
    answers.append(rows[0])
out["read_ms"] = reads
out["read_median_ms"] = round(statistics.median(reads), 2)
out["first_rows"] = answers  # must agree between the engines
out["memory_mb"] = round(psutil.Process().memory_info().rss / 1e6)
out["disk_mb"] = round(sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6, 1)
print(json.dumps(out, default=str))
