"""Is the Distill server there, does it know the app's key, and what did it record?

    python check.py                 # reads DISTILL_URL and DISTILL_API_KEY
    python check.py --runs 10       # also the last 10 pieces of work: needs DISTILL_READING_KEY too

It only reads. Python 3.9 or later, nothing to install. It ends with 1 when something is wrong.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class Wrong(Exception):
    pass


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any) -> None:  # another host has no business with the key
        return None


def main() -> int:
    asked = argparse.ArgumentParser(description="Looks at a Distill server from the side of an app.")
    asked.add_argument("--runs", type=int, metavar="N", help="also show the last N runs, 200 at most")
    most = asked.parse_args().runs
    try:
        url, key = _setting("DISTILL_URL").rstrip("/"), _setting("DISTILL_API_KEY")
        health = _get(url, "/v1/health")
        if not isinstance(health, dict) or "store" not in health:
            raise Wrong(f"{url} answers, but it isn't a Distill server.")
        print(f"The server is there. It {'records' if health['store'] else 'passes calls on and records nothing'}.")
        jobs = _get(url, "/v1/slices", key)["slices"]
        print(f"It knows the app's key. {len(jobs)} of the app's tasks have a small model.")
        if most:
            _runs(url, _setting("DISTILL_READING_KEY"), most)
    except Wrong as e:
        print(f"WRONG: {e}")
        return 1
    return 0


def _runs(url: str, key: str, most: int) -> None:
    page = _get(url, f"/v1/runs?limit={most}", key)
    if not page["runs"]:
        raise Wrong("No run is recorded. Use the app once, wait two seconds, and look again.")
    if not page["keeps_text"]:
        print("The server keeps counts only, so no run has text here, whatever the app says.")
    for run in page["runs"]:
        calls = _get(url, "/v1/runs/" + urllib.parse.quote(run["id"], safe="").replace(".", "%2E"), key)["calls"]
        text = f"text of {run['with_text']}" if page["keeps_text"] else "counts"
        print(f"\n{run['at']}  {run['id']}\n  {run['calls']} calls, {text}, outcome: {json.dumps(run['outcome'])}")
        for call in calls:
            said = call["said"]
            whose = [name for name in ("user", "conversation") if said[name]]
            whose += [f"{said['documents']} documents"] if said["documents"] else []
            print(f"  - {call['task'] or 'NO TASK'}: {call['asked_of']}, answered by {call['by']}, {call['status']}")
            print(f"    says its {' and '.join(whose)}" if whose else "    doesn't say whose it is")
        for trouble in _troubles(run, calls):
            print(f"  ! {trouble}")


def _troubles(run: dict[str, Any], calls: list[dict[str, Any]]) -> list[str]:
    found = []
    if run["put_together"] != "told by the app":
        found.append(
            "These calls came without a run. They were made outside of one, or by a client that isn't connected."
        )
    if any(not call["task"] for call in calls):
        found.append("A call without a task: Distill can't tell what kind of work it was.")
    return found


def _get(url: str, path: str, key: str = "") -> Any:
    try:
        ask = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})  # noqa: S310
        with urllib.request.build_opener(_Stay).open(ask, timeout=15) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            raise Wrong(f"{url} sends calls on to {e.headers.get('Location')}. Use that address.") from None
        raise Wrong(f"{path.partition('?')[0]} answered {e.code}: {_said(e)}") from None
    except (OSError, ValueError) as e:
        raise Wrong(f"{url} can't be reached: {getattr(e, 'reason', e)}") from None


def _said(e: urllib.error.HTTPError) -> str:
    try:
        return str(json.load(e)["error"]["message"])
    except (OSError, ValueError, KeyError, TypeError):
        return "it isn't Distill that says so. Is the address right?"


def _setting(name: str) -> str:
    if value := os.environ.get(name, "").strip():
        return value
    raise Wrong(f"Set {name} first.")


if __name__ == "__main__":
    sys.exit(main())
