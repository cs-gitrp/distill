"""Tools that misbehave, for `test_live.py`. Started in a process of their own."""

import os
import socket
import subprocess
import sys
import time

from distill_envs.live import World


def broken(start):
    raise RuntimeError("no index here")


def make(start):
    kept = []

    def hang():
        time.sleep(60)

    def die():
        os._exit(3)

    def shout():
        print("noise" * 1000, flush=True)
        os.write(1, b'{"answer": "forged"}\n')
        return "quiet"

    def flood():
        return "x" * 5_000_000

    def reach():
        socket.create_connection(("127.0.0.1", start["port"]), timeout=2)
        return "reached"

    def look_up():
        return socket.getaddrinfo("example.com", 80)

    def spawn():
        return subprocess.run([sys.executable, "-c", "print(1)"], check=True, capture_output=True).returncode

    def secrets():
        return sorted(k for k in os.environ if "SECRET" in k or "KEY" in k)

    def odd():
        return {"when": float("inf"), "text": "नमस्ते \ud83d"}

    def keep(value):
        kept.append(value)
        return len(kept)

    def fail():
        raise ValueError("no such order")

    named = (hang, die, shout, flood, reach, look_up, spawn, secrets, odd, keep, fail)
    return World({f.__name__: f for f in named}, lambda: kept)
