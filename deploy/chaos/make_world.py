"""Writes everything the test cluster needs around the chart: fresh keys, a disk, the stand-ins, and small models that
are already part of the way through their rollout.

    python make_world.py <folder> <image> [--provider another.py] [--apps web other] [--keep off|metadata|content]

Makes world.json (for kubectl), values.json (for helm), rollouts.jsonl (for the store's disk) and keys.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from distill_evals.card import digest

from customers import OPENING

HERE = Path(__file__).parent
OURS, WORLD = "distill", "world"
APPS = "web", "other"  # the crowd's, and a neighbour whose provider hangs (suite.py)
READS = {"question": {"text": [3, 400]}, "asks_for_opinion": "yes_or_no"}
CASES = {
    "prompt": OPENING + "\n{history}\n{question}",
    "cases": [{"id": "pets-1", "history": [], "message": "how much?", "has": [["pets"]], "hasnt": []}],
}
# task -> the student that has it, and how far its rollout has got. A step takes ten minutes, so the suite can't walk
# them; the server reads them from its own record, as after any restart. "start" takes its first step for real.
TASKS: dict[str, tuple[str, float]] = {
    "start": ("student-b", 0.0),
    "watched": ("student-a", 0.0),
    "kept": ("student-b", 0.5),
    "hung": ("student-b", 1.0),
    "byhand": ("student-b", 1.0),
    "dead": ("student-a", 1.0),
    "cut": ("student-c", 1.0),
    "sick": ("student-a", 1.0),
}
# stand-in -> the port it has on this machine
PORTS = {"provider": 30090, "student-a": 30091, "student-b": 30092, "student-c": 30093, "room": 30094}


def weights(task: str) -> str:
    return hashlib.sha256(task.encode()).hexdigest()


def model(task: str) -> str:
    """Named after its weights: the server takes no other card."""
    return f"small-{task}-{weights(task)[:12]}"


def card(task: str) -> dict[str, Any]:
    serves = {
        "tenant": "shop", "app": "web", "task": task, "opening": OPENING, "reads": READS, "model": model(task),
        "asks": {}, "slow_s": 1.5, "cases": "cases.json", "ending": "", "tools": [],
    }  # fmt: skip
    made_up = {
        "slice": f"shop/{task}",
        "serves": serves,
        "answer": "promote",
        "gates": [{"name": "made up", "ok": True}],
        "learned_from": {"synthetic": 1},
        "model": {"name": model(task), "weights": f"sha256:{weights(task)}"},
        "rule": {"touches": []},
    }
    made_up["evidence"] = {"cases.json": "sha256:" + hashlib.sha256(json.dumps(CASES).encode()).hexdigest()}
    return made_up | {"hash": digest(made_up)}


def record() -> str:
    lines = []
    for task, (_, share) in TASKS.items():
        row = {"slice": f"shop/web/{task}", "student": model(task), "card": card(task)["hash"], "at": time.time() - 600}
        if share:
            lines.append(row | {"stage": "canary", "share": 0.01, "why": "approved"})
        if share == 1:
            lines.append(row | {"stage": "production", "share": 1.0, "why": "step held"})
        elif share:
            lines.append(row | {"stage": "canary", "share": share, "why": "step held"})
    return "".join(json.dumps(line) + "\n" for line in lines)


def address(who: str) -> str:
    return f"http://{who}.{WORLD}.svc:9000/v1"


def values(image: str, apps: Sequence[str] = APPS, keep: str = "content") -> dict[str, Any]:
    def key(name: str) -> dict[str, str]:
        return {"secret": "keys", "key": name}

    repository, _, tag = image.rpartition(":")
    slices = []
    for task, (student, _) in TASKS.items():
        small = {"model": model(task), "base_url": address(student), "key": key("student"), "timeout_s": 2}
        about = {"tenant": "shop", "app": "web", "task": task, "opening": OPENING, "reads": READS}
        slices.append(about | {"card": f"cards/{task}.json", "student": small})
    items = [{"key": f"{t}.json", "path": f"cards/{t}.json"} for t in TASKS] + [
        {"key": "cases.json", "path": "cases.json"}
    ]
    app = {"tenant": "shop", "upstream": address("provider"), "upstreamKey": key("provider"), "keep": keep}
    world = {"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": WORLD}}}
    return {
        "image": {"repository": repository, "tag": tag, "pullPolicy": "Never"},
        "codeKey": key("code"), "approverKey": key("approver"), "webhook": key("webhook"),
        "apps": [app | {"name": a, "key": key(a)} | ({"readerKey": key("reader")} if a == "web" else {}) for a in apps],
        "slices": slices, "cards": {"configMap": "cards", "items": items},
        "keepText": tag == "text",
        "server": {"resources": {"requests": {"cpu": "500m", "memory": "1Gi"}, "limits": {"memory": "5Gi"}}},
        "store": {"size": "200Mi", "storageClass": "the-disk"},
        "front": {"service": {"type": "NodePort", "nodePort": 30080}},
        "networkPolicy": {
            "egress": [{"to": [world], "ports": [{"port": 9000}]}],
            "toServer": [{"ipBlock": {"cidr": "172.16.0.0/12"}}],  # this machine, through Docker's network
        },
    }  # fmt: skip


def stand_in(who: str, image: str, script: str) -> list[dict[str, Any]]:
    labels = {"app": who}
    env = {"WHO": who, "MODELS": " ".join(model(t) for t, (s, _) in TASKS.items() if s == who)}
    env["NOTES"] = f"/notes/{who}"
    container = {
        "name": who, "image": image, "imagePullPolicy": "Never",
        "command": ["/app/bin/python", f"/stand-ins/{script}"],
        "env": [{"name": k, "value": v} for k, v in env.items()],
        "readinessProbe": {"tcpSocket": {"port": 9000}, "periodSeconds": 1},
        "volumeMounts": [{"name": "script", "mountPath": "/stand-ins"}, {"name": "notes", "mountPath": "/notes"}],
        "securityContext": {"runAsUser": 0},  # the folder on the node is root's
    }  # fmt: skip
    pod = {
        "terminationGracePeriodSeconds": 1,
        "containers": [container],
        "volumes": [
            {"name": "script", "configMap": {"name": "stand-ins"}},
            {"name": "notes", "hostPath": {"path": "/var/notes", "type": "DirectoryOrCreate"}},
        ],
    }
    port = {"port": 9000, "targetPort": 9000, "nodePort": PORTS[who]}
    return [
        {
            "apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": who, "namespace": WORLD},
            "spec": {"replicas": 1, "selector": {"matchLabels": labels},
                     "template": {"metadata": {"labels": labels}, "spec": pod}},
        },
        {
            "apiVersion": "v1", "kind": "Service", "metadata": {"name": who, "namespace": WORLD},
            "spec": {"type": "NodePort", "selector": labels, "ports": [port]},
        },
    ]  # fmt: skip


def world(image: str, keys: dict[str, str], provider: Path) -> dict[str, Any]:
    def thing(kind: str, name: str, namespace: str | None = None, version: str = "v1", **more: Any) -> dict[str, Any]:
        about = {"name": name} | ({"namespace": namespace} if namespace else {})
        return {"apiVersion": version, "kind": kind, "metadata": about} | more

    ours = thing("Namespace", OURS)
    ours["metadata"]["labels"] = {"pod-security.kubernetes.io/enforce": "restricted"}
    disk = {
        "capacity": {"storage": "200Mi"}, "accessModes": ["ReadWriteOnce"], "storageClassName": "the-disk",
        "persistentVolumeReclaimPolicy": "Retain", "hostPath": {"path": "/mnt/distill/store", "type": "Directory"},
    }  # fmt: skip
    cards = {f"{task}.json": json.dumps(card(task)) for task in TASKS} | {"cases.json": json.dumps(CASES)}
    alone = {
        "type": "NodePort", "ports": [{"port": 8080, "targetPort": 8080, "nodePort": 30081}],
        "selector": {"app.kubernetes.io/instance": "distill", "app.kubernetes.io/component": "server"},
    }  # fmt: skip
    scripts = {f.name: f.read_text(encoding="utf-8") for f in (HERE / "stand_ins.py", provider)}
    items = [
        ours, thing("Namespace", WORLD), thing("PersistentVolume", "the-disk", spec=disk),
        thing("Secret", "keys", OURS, stringData=keys), thing("ConfigMap", "cards", OURS, data=cards),
        thing("Service", "server-alone", OURS, spec=alone), thing("ConfigMap", "stand-ins", WORLD, data=scripts),
    ]  # fmt: skip
    for who in PORTS:
        items += stand_in(who, image, provider.name if who == "provider" else "stand_ins.py")
    return {"apiVersion": "v1", "kind": "List", "items": items}


if __name__ == "__main__":
    wanted = argparse.ArgumentParser()
    wanted.add_argument("folder", type=Path)
    wanted.add_argument("image")
    wanted.add_argument("--provider", type=Path, default=HERE / "stand_ins.py")
    wanted.add_argument("--apps", nargs="+", default=APPS, choices=APPS)
    wanted.add_argument("--keep", default="content", choices=("off", "metadata", "content"))
    args = wanted.parse_args()
    keys = {name: secrets.token_hex(24) for name in ("code", "approver", *APPS, "reader", "provider", "student")}
    keys["webhook"] = f"http://room.{WORLD}.svc:9000/hook"
    args.folder.mkdir(parents=True, exist_ok=True)
    (args.folder / "world.json").write_text(json.dumps(world(args.image, keys, args.provider)))
    (args.folder / "values.json").write_text(json.dumps(values(args.image, args.apps, args.keep)))
    (args.folder / "rollouts.jsonl").write_text(record())
    (args.folder / "keys.json").write_text(json.dumps(keys))
