"""How much time the gateway adds, in the cluster, at a few steady rates. Bar: C1.overhead_production (p99 < 15 ms).

    python load.py <folder from make_world.py> <result.json>

k6, the provider, the gateway and Kubernetes share one small machine, so this says what the gateway costs there, not
what it costs on a server of its own. The ways take turns request by request (ask.js). What is added at the 99th
percentile is the difference of the two percentiles, and the rounds of each rate show how far that number wanders.
Above 50 a second everything goes through the front, as customers do: one process may not manage alone, depending on
the machine, and what the front makes of that is the question.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE, ROOT = Path(__file__).parent, Path(__file__).resolve().parents[2]
BAR = next(
    b
    for b in json.loads((ROOT / "evals/bars/2026-12-24-phase1.json").read_text())["bars"]
    if b["id"] == "C1.overhead_production"
)
EACH, FRONT = "direct server front", "front front front front direct"
# requests a second, for how many seconds, who gets them, and how long the model takes. EVALS names the rates
# 50, 200 and 1,000. The step of 5 s is nearer to real models: hundreds of requests are open at once.
# This machine can't do 1,000 a second (ADR-0014), so a request that fails there is published and stops nobody.
CARRIES = 200
STEPS = ((50, 120, EACH, 0.05), (200, 60, FRONT, 0.05), (100, 60, FRONT, 5), (1000, 60, FRONT, 0.05))
ROUNDS = 5
OURS = "app.kubernetes.io/component="
PARTS = {
    "server": ("distill", f"{OURS}server"),
    "spares": ("distill", f"{OURS}spare"),
    "front": ("distill", f"{OURS}front"),
    "provider": ("world", "app=provider"),
}


def run(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=300).stdout.strip()


def processors_used() -> dict[str, float]:
    """Seconds of processor time so far, of every part."""
    out = {}
    for part, (namespace, label) in PARTS.items():
        pods = json.loads(run("kubectl", "get", "pods", "-n", namespace, "-l", label, "-o", "json"))["items"]
        out[part] = 0.0
        for p in pods:
            container = p["status"]["containerStatuses"][0]["containerID"].removeprefix("containerd://")
            node = ("docker", "exec", "distill-control-plane")
            pid = json.loads(run(*node, "crictl", "inspect", container))["info"]["pid"]
            group = run(*node, "cat", f"/proc/{pid}/cgroup").rpartition(":")[2]
            out[part] += int(run(*node, "cat", f"/sys/fs/cgroup{group}/cpu.stat").split()[1]) / 1e6
    ticks = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    out["everything on this machine"] = (sum(ticks) - ticks[3] - ticks[4]) / os.sysconf("SC_CLK_TCK")
    return out


def recorded() -> dict[str, int]:
    with urllib.request.urlopen("http://127.0.0.1:30081/v1/health", timeout=60) as r:
        about: dict[str, int] = json.load(r)["capture"]
    return about


def measure(rate: int, seconds: int, turns: str, takes: float, key: str) -> dict[str, Any]:
    out = Path(tempfile.mkdtemp()) / "k6.json"
    env = {"RATE": rate, "SECONDS": seconds, "ROUNDS": ROUNDS, "TURNS": turns, "TAKES": takes, "KEY": key, "OUT": out}
    before, had, began = processors_used(), recorded(), time.monotonic()
    subprocess.run(
        ["k6", "run", "--quiet", *(x for k, v in env.items() for x in ("-e", f"{k}={v}")), str(HERE / "ask.js")],
        check=True,
    )
    used, took = processors_used(), time.monotonic() - began
    while (have := recorded())["waiting"] and time.monotonic() - began < took + 60:
        time.sleep(1)
    k6 = json.loads(out.read_text())

    def at(name: str, what: str) -> float:
        return float(k6[name]["values"].get(what, 0)) if name in k6 else 0.0

    found: dict[str, Any] = {"requests_a_second": rate, "seconds": seconds, "the_model_takes_s": takes}
    found["not_sent"] = int(at("dropped_iterations", "count"))  # k6 had nobody free to send it
    ways = sorted(set(turns.split()))
    for way in ways:
        found[way] = {"n": int(at(way, "count")), "failed": int(at(f"{way}_failed", "count"))}
        found[way] |= {k: round(at(way, stat), 2) for k, stat in (("p50", "med"), ("p95", "p(95)"), ("p99", "p(99)"))}
    found["failed_with_status"] = {s: n for s in (0, 429, 500, 502, 503, 504) if (n := int(at(f"said_{s}", "count")))}
    ours = [way for way in ways if way != "direct"]
    for way in ours:
        rounds = [at(f"{way}_{r}", "p(99)") - at(f"direct_{r}", "p(99)") for r in range(ROUNDS)]
        added = {k: round(found[way][k] - found["direct"][k], 2) for k in ("p50", "p95", "p99")}
        found[f"added_by_{way}"] = added | {"p99_of_each_round": [round(x, 2) for x in rounds]}
    found["processors_busy"] = {part: round((used[part] - before[part]) / took, 2) for part in used}
    ends = "written", "dropped", "failed", "texts_done", "texts_dropped"
    found["records"] = {k: have[k] - had[k] for k in ends}  # with the ten seconds before
    found["passed"] = found["not_sent"] == 0 and all(
        found[way]["failed"] == 0 and found[f"added_by_{way}"]["p99"] < BAR["value"] for way in ours
    )
    return found


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    key = json.loads((folder / "keys.json").read_text())["web"]
    found = [measure(*step, key) for step in STEPS]
    model = next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    made = {
        "eval": "C1.overhead_production",
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run": "/".join(os.environ.get(k, "") for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY"))
        + f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
        "where": f"GitHub Actions, {os.cpu_count()} processors ({model.partition(': ')[2]}), Linux "
        f"{platform.release()}; "
        "k6, the stand-in provider, the gateway and Kubernetes share them",
        "rule": "evals/bars/2026-12-24-phase1.json",
        "about": "4 KB asked, 0.7 KB answered, not streamed; the store records counts and timings",
        "bar": f"added p99 {BAR['op']} {BAR['value']} ms, nothing failed, nothing left unsent",
        "rates": found,
    }
    out.write_text(json.dumps(made, indent=1) + "\n")
    print(json.dumps(made, indent=1))
    broken = [
        f"{f['requests_a_second']} a second: {f[w]['failed']} failed"
        for f in found
        for w in ("server", "front")
        if f["requests_a_second"] <= CARRIES and w in f and f[w]["failed"]
    ]
    # a slow shared machine is no reason to stop a change; a request that fails is
    sys.exit("; ".join(broken) if broken else 0)
