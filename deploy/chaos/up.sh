#!/usr/bin/env bash
# Makes the test cluster and installs the chart in it: up.sh <image> <folder for keys and values> [another provider]
set -euo pipefail
image=$1 folder=$2 provider=$(realpath "${3:-$(dirname "$0")/stand_ins.py}") here=$(cd "$(dirname "$0")" && pwd)
sudo "$here/disk.sh" make
kind create cluster --config "$here/kind.yaml" --wait 120s
kind load docker-image "$image" --name distill
(cd "$here/../../backend" && uv run --no-sync python "$here/make_world.py" "$folder" "$image" "$provider")
sudo install -o 65532 -g 65532 "$folder/rollouts.jsonl" /mnt/distill/store/rollouts.jsonl
kubectl apply --server-side -f "$folder/world.json"
helm install distill "$here/../helm/distill" -n distill -f "$folder/values.json" --wait --timeout 5m
kubectl wait deploy --all -n world --for=condition=Available --timeout=60s
helm test distill -n distill --logs
kubectl get pods -A -o wide
