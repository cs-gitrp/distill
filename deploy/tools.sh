#!/usr/bin/env bash
# Puts exact versions of the cluster tools into /usr/local/bin, each checked by its hash (Linux, GitHub Actions).
set -euo pipefail
cd "$(mktemp -d)"
get() { # url, sha256, name of the program inside
  curl -sSfL --retry 3 -o got "$1"
  echo "$2  got" | sha256sum -c --quiet
  case $1 in *.tar.gz) tar xzf got && sudo install "$(find . -type f -name "$3" | head -1)" /usr/local/bin/ ;; *) sudo install got "/usr/local/bin/$3" ;; esac
  rm -rf ./*
}
get https://github.com/kubernetes-sigs/kind/releases/download/v0.33.0/kind-linux-amd64 \
  aee6151561422756b764a4ae28e7f44cda5af5a9eead3cc9985112b1de8d8e0d kind
get https://dl.k8s.io/release/v1.37.0/bin/linux/amd64/kubectl \
  6129359f4e1f3848a5572ccb0b26cf28b8ca08cef38c95a765b2f64a2c961a2f kubectl
get https://get.helm.sh/helm-v4.3.3-linux-amd64.tar.gz \
  6cdf79e68da335e67f615c89c9ff090ff4733dbfef5ee8fd5f93ffbdd7460656 helm
get https://github.com/yannh/kubeconform/releases/download/v0.8.0/kubeconform-linux-amd64.tar.gz \
  9bc2bffbf71f261128533edaf912153948b7ff238f9a531ae6d34466ec287883 kubeconform
get https://github.com/grafana/k6/releases/download/v2.4.0/k6-v2.4.0-linux-amd64.tar.gz \
  5a5ecf23529ccf93135bc7e5b0c1cd5126ecf5f2672e22eed1556a0ab74abb87 k6
kind version && helm version --short && k6 version
