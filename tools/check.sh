#!/usr/bin/env bash
# Every check CI runs, side by side. Prints only what failed, then a summary.
cd "$(dirname "$0")/.." || exit 1
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
run() { local name=$1; shift; ( "$@" >"$out/$name" 2>&1; echo $? >"$out/$name.rc" ) & }
run lint uv run --no-sync ruff check .
run format uv run --no-sync ruff format --check .
run types uv run --no-sync mypy
run tests uv run --no-sync pytest -q
run bars uv run --no-sync python tools/check_bars.py
run gpu-ledger uv run --no-sync python tools/check_gpu_ledger.py
run links uv run --no-sync python tools/check_links.py
wait
bad=0
for rc in "$out"/*.rc; do
  name=$(basename "$rc" .rc)
  if [ "$(cat "$rc")" = 0 ]; then echo "ok    $name: $(tail -1 "$out/$name")"; else bad=1; echo "FAIL  $name"; cat "$out/$name"; fi
done
exit $bad
