# deploy

- `space/`: the prototype server on a free Hugging Face Space ([ADR-0007](../adr/0007-prototype-host.md)).
- `image/`: the server's image for a cluster, in two flavours: `counts`, and `text` with the name finder and its model.
  Without the chart, give it a minute to stop (`docker stop -t 60`): it still writes down what it has.
  `check.sh` shows that it has no shell or build tools, isn't root, and stops cleanly.
- `helm/distill/`: the chart ([ADR-0014](../adr/0014-one-server-with-spares.md)). `helm/example.yaml` shows every
  setting that names a secret; `helm/check.sh` checks it against Kubernetes' schemas and tries what it must refuse.
- `chaos/`: a kind cluster with stand-ins for the provider, the students and the alert room. `suite.py` takes one thing
  after another away while `customers.py` keeps calling and compares each answer with what the model really said.
- `load/`: how much time the gateway adds, with k6.
- `tools.sh`: kind, kubectl, helm, kubeconform and k6, at fixed versions with their hashes.

`.github/workflows/cluster.yml` runs all of it on a change to these folders or to the server. The results that count are
in `results/`; the bars were announced in `evals/bars/` before the first run.

```sh
helm install distill deploy/helm/distill -n distill -f my-values.yaml   # my-values.yaml names secrets, it holds none
helm test distill -n distill
```

Docker and kind don't run on the PC this is written on. Locally: `bash deploy/helm/check.sh` (needs helm and
kubeconform), and from `backend/`, `uv run --no-sync pytest -q --rootdir ../deploy/chaos ../deploy/chaos`.

Not here yet: Argo CD and Argo Rollouts, Terraform, dashboards, more than one node.
