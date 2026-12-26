import shutil, subprocess, threading, time
from pathlib import Path
from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import TraceStore

AT = Path("/mnt/distill-store")
def disk(what): subprocess.run(["sudo", "deploy/chaos/disk.sh", what], check=True)
n = 0
def event(user="u"):
    global n; n += 1
    return CaptureEvent(request_id=f"r{n}", tenant="t", app="a", at=time.time(), endpoint="e", model="m", route="original", status=200,
        streamed=False, completed=True, total_ms=1, upstream_ms=1, overhead_ms=1, first_byte_ms=1, keep=Keep.METADATA, task="x"*20000, links=Links(user=user))
def attempt(name, f):
    t = time.time()
    try: print(f"  {name}: {f()!r} in {time.time()-t:.2f}s", flush=True)
    except BaseException as e: print(f"  {name}: {type(e).__mro__[0].__name__}: {str(e)[:300]} in {time.time()-t:.2f}s", flush=True)
def fresh():
    for p in AT.iterdir():
        if p.name.startswith("t.duckdb"): p.unlink()
    s = TraceStore(AT / "t.duckdb"); s.write([event() for _ in range(300)]); return s
for order in ("write first", "delete first", "many"):
    print(order); s = fresh(); disk("fill")
    if order == "write first": attempt("write full", lambda: s.write([event()]))
    if order == "many":
        for _ in range(5): attempt("write full", lambda: s.write([event() for _ in range(50)]))
    attempt("delete nobody full", lambda: s.delete("t", "user", "nobody"))
    attempt("delete u full", lambda: s.delete("t", "user", "u"))
    attempt("write full", lambda: s.write([event("v")]))
    attempt("count full", lambda: s.count("t"))
    disk("empty")
    attempt("write after", lambda: s.write([event("v")]))
    attempt("count after", lambda: s.count("t"))
    attempt("delete after", lambda: s.delete("t", "user", "u"))
    attempt("count after", lambda: s.count("t"))
    attempt("write after", lambda: s.write([event("v")]))
    attempt("close", s.close)
    print("  ", [ (p.name, p.stat().st_size) for p in AT.iterdir()])
print("stall"); s = fresh(); disk("stall")
t = threading.Thread(target=lambda: attempt("write stalled", lambda: s.write([event("v")]))); t.start(); time.sleep(3); print("  still waiting:", t.is_alive())
disk("go"); t.join(); attempt("count", lambda: s.count("t")); s.close()
print("blip"); s = fresh(); disk("break"); attempt("delete broken", lambda: s.delete("t", "user", "u")); disk("heal")
for _ in range(3): attempt("write after the blip", lambda: s.write([event("v")]))
attempt("close", s.close); disk("mend")
print("break"); s = fresh(); disk("break")
for _ in range(3): attempt("write broken", lambda: s.write([event("v")]))
attempt("delete broken", lambda: s.delete("t", "user", "u")); attempt("count", lambda: s.count("t"))
print(subprocess.run("grep distill-store /proc/mounts; sudo dmesg | tail -15", shell=True, capture_output=True, text=True).stdout)
attempt("close", s.close); del s
disk("mend"); s = TraceStore(AT / "t.duckdb"); attempt("count mended", lambda: s.count("t")); attempt("write", lambda: s.write([event("v")]))
