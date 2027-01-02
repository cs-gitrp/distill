#!/usr/bin/env bash
# Makes the test cluster and installs the chart in it: up.sh <image> <folder for keys and values> [options of make_world.py]
set -euo pipefail
image=$1 folder=$2 here=$(cd "$(dirname "$0")" && pwd)
shift 2
sudo "$here/disk.sh" make
kind create cluster --config "$here/kind.yaml" --wait 120s
kind load docker-image "$image" --name distill
uv run --no-sync --project "$here/../../backend" python "$here/make_world.py" "$folder" "$image" "$@"
sudo install -o 65532 -g 65532 "$folder/rollouts.jsonl" /mnt/distill/store/rollouts.jsonl
kubectl apply --server-side -f "$folder/world.json"
helm install distill "$here/../helm/distill" -n distill -f "$folder/values.json" --wait --timeout 5m
kubectl wait deploy --all -n world --for=condition=Available --timeout=60s
helm test distill -n distill --logs
kubectl get pods -A -o wide
