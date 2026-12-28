#!/usr/bin/env bash
# Every check CI runs, and the unit tests of deploy/, side by side. Prints only what failed, then a summary.
cd "$(dirname "$0")/.." || exit 1
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
run() { local name=$1; shift; ( "$@" >"$out/$name" 2>&1; echo $? >"$out/$name.rc" ) & }
run lint uv run --no-sync ruff check . ../deploy ../skills
run format uv run --no-sync ruff format --check . ../deploy ../skills
run types uv run --no-sync mypy
# the gateway's tests open real sockets and wait on them; the rest is quick
run tests-gateway uv run --no-sync pytest -q --tb=short gateway
run tests-rest uv run --no-sync pytest -q --tb=short --ignore=gateway/tests
run tests-deploy uv run --no-sync pytest -q --tb=short --rootdir ../deploy/chaos ../deploy/chaos
run bars uv run --no-sync python tools/check_bars.py
run gpu-ledger uv run --no-sync python tools/check_gpu_ledger.py
run links uv run --no-sync python tools/check_links.py
run ledger uv run --no-sync python tools/ledger.py verify
run cards uv run --no-sync python tools/check_cards.py
wait
bad=0
for rc in "$out"/*.rc; do
  name=$(basename "$rc" .rc)
  if [ "$(cat "$rc")" = 0 ]; then echo "ok    $name: $(tail -1 "$out/$name")"; else bad=1; echo "FAIL  $name"; tail -45 "$out/$name" | cut -c1-240; fi
done
exit $bad
