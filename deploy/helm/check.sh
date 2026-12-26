#!/usr/bin/env bash
# The chart is well formed, fits Kubernetes' own schemas, and refuses what would be dangerous: check.sh [values.json]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) chart=distill
more=${1:-$here/example.yaml}
cd "$here"
helm lint --strict $chart -f "$more"
schemas=$(mktemp -d) # they come from GitHub one by one, and now and then one doesn't
for try in 1 2 3 4 5; do
  helm template distill $chart -f "$more" | kubeconform -strict -summary -cache "$schemas" -kubernetes-version 1.37.0 && break
  [ $try -lt 5 ] && sleep $((try * 3)) || exit 1
done

caches=$(helm template distill $chart -f example.yaml | grep -c '"cache\\"') # in example.yaml, and only the server may
[ "$caches" = 1 ] || { echo "$caches parts have a cache, and deletions reach only the server's"; exit 1; }

front() { helm template distill $chart -f example.yaml "$@" | grep 'checksum/config' | head -1; }
[ "$(front)" != "$(front --set front.serverTakes=300)" ] || { echo "the front's pods don't hear of a new nginx.conf"; exit 1; }
twice='{"tenant":"documind","app":"web","task":"x","opening":"x","reads":{"question":{"text":[3,400]}},"student":{"model":"m","base_url":"https://s.example"}}'

refused() { # what it is, a piece of the reason, the values
  local what=$1 why=$2
  shift 2
  if said=$(helm template distill $chart -f example.yaml "$@" 2>&1); then echo "NOT REFUSED: $what" && exit 1; fi
  grep -q -- "$why" <<<"$said" || { echo "refused for another reason: $what: $said"; exit 1; }
  echo "refused: $what"
}
refused "keeping records longer than 90 days" "maximum" --set retentionDays=91
refused "an app that could approve itself" "approve its own model" --set approverKey.key=documind-web
refused "an app that could read the records back" "could read what was recorded" --set apps[0].readerKey.key=documind-web
refused "an app that could say what a model learned from" "learned from nobody" --set apps[0].trainerKey.key=documind-web
refused "a thing to touch that isn't on the list" "touches" --set apps[0].touches.refund[0]=mony
refused "two apps with one key" "have the same key" --set apps[1].tenant=x --set apps[1].name=y \
  --set apps[1].upstream=groq --set apps[1].key.secret=distill --set apps[1].key.key=documind-web \
  --set apps[1].upstreamKey.secret=distill --set apps[1].upstreamKey.key=groq
refused "one reading key for two apps" "same readerKey" --set apps[1].tenant=x --set apps[1].name=y \
  --set apps[1].upstream=groq --set apps[1].key.secret=distill --set apps[1].key.key=y --set apps[1].upstreamKey.secret=distill \
  --set apps[1].upstreamKey.key=groq --set apps[1].readerKey.secret=distill --set apps[1].readerKey.key=documind-reader
refused "a training job that could approve" "approve its own model" --set approverKey.key=documind-trainer
refused "a small model's server that could approve" "gets to see it" --set approverKey.key=student
refused "a cache of what may not be kept" "can't have a cache" --set apps[0].keep=off
refused "prices nobody can find" "cards.configMap" --set cards.configMap= --set slices=null
refused "one task twice" "twice" --set-json "slices=[$twice,$twice]"
refused "a list that names nobody and lets everybody in" "for everybody" --set-json networkPolicy.from=[]
refused "a provider that the network policy shuts out" "let it out" --set apps[0].upstream=http://vllm.models.svc:8000/v1
refused "a key written into the values" "apps/0/key" --set-string apps[0].key=dk_live
refused "keys sent unencrypted out of the cluster" "upstream" --set apps[0].upstream=http://api.example.com/v1
refused "a second server" "replicas" --set server.replicas=2
refused "only one spare" "minimum" --set spare.replicas=1
refused "a front image that can change" "pattern" --set front.image=nginx:latest
refused "a slice for an app that isn't there" "no such app" --set slices[0].app=wbe
refused "a card nobody can find" "slice rewrite has a card" --set cards.configMap= --set prices=
refused "a typing mistake" "retentionDay" --set retentionDay=30
