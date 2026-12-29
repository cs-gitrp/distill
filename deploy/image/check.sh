#!/usr/bin/env bash
# Runs one image the way the chart does and looks at what matters: check.sh <image> <counts|text>
set -euo pipefail
image=$1 text=$([ "$2" = text ] && echo 1 || echo 0) key=$(openssl rand -hex 32)
app='[{"tenant":"t","name":"a","upstream":"groq","key_env":"K","upstream_key_env":"G"}]'
common=(--read-only --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp --tmpfs /data:uid=65532
  -e DISTILL_CODE_KEY="$key" -e DISTILL_APPS="$app" -e K=one -e G=g -e DISTILL_DB=/data/t.duckdb -e DISTILL_KEEP_TEXT="$text")
trap 'docker logs distill-check 2>&1 | tail -30; docker rm -f distill-check >/dev/null' EXIT

began=$(date +%s%N)
docker run -d --name distill-check -p 127.0.0.1:8080:8080 "${common[@]}" "$image" >/dev/null
until said=$(curl -sf localhost:8080/v1/health); do
  sleep 0.1
  [ "$(docker inspect -f '{{.State.Running}}' distill-check)" = true ] || { echo "it stopped by itself"; exit 1; }
  [ $((($(date +%s%N) - began) / 1000000000)) -lt 180 ] || { echo "no answer in 3 minutes"; exit 1; }
done
echo "answers after $((($(date +%s%N) - began) / 1000000)) ms: $said"
[[ $said == *'"store":true'* ]]
echo "size: $(docker image inspect -f '{{.Size}}' "$image" | awk '{print int($1/1e6)}') MB, memory: $(docker stats --no-stream --format '{{.MemUsage}}' distill-check)"
[ "$(docker inspect -f '{{.Config.User}}' "$image")" = 65532 ]
for tool in sh bash apt pip uv gcc curl; do # none of these may be inside
  docker run --rm --entrypoint $tool "$image" --version >/dev/null 2>&1 && { echo "$tool is in the image"; exit 1; }
done
# a call that names 1,400 documents, in two pieces as a network may deliver it: 16 KB is the most by default
exec 3<>/dev/tcp/127.0.0.1/8080
printf 'GET /v1/health HTTP/1.1\r\nHost: x\r\nX-Distill-Sources: %s' "$(printf 'document-%04d,' $(seq 1400))" >&3
sleep 0.5
printf 'end\r\n\r\n' >&3
read -r -t 10 said <&3
exec 3>&-
[[ $said == *" 200 "* ]] || { echo "long headers are refused: $said"; exit 1; }
began=$(date +%s%N)
docker stop -t 30 distill-check >/dev/null
[ "$(docker inspect -f '{{.State.ExitCode}}' distill-check)" = 0 ] || { echo "a stop did not end well"; exit 1; }
echo "stopped in $((($(date +%s%N) - began) / 1000000)) ms"

# the same key for an app and for the approver: the server itself has to refuse, as the chart can't see the keys
if docker run --rm "${common[@]}" -e DISTILL_KEEP_TEXT=0 -e DISTILL_APPROVER_KEY=one "$image" >/tmp/refused 2>&1; then
  echo "an app may approve itself" && exit 1
fi
grep -q "so it could approve a model by itself" /tmp/refused && echo "an app's key is refused as the approver's"
