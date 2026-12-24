import json
from pathlib import Path

BARS = Path(__file__).resolve().parents[3] / "evals" / "bars"


def test_bar_files_are_dated_and_well_formed():
    files = sorted(BARS.glob("*.json"))
    assert files
    for f in files:
        body = json.loads(f.read_text(encoding="utf-8"))
        assert f.name.startswith(body["registered"])
        ids = [b["id"] for b in body.get("bars", [])]
        assert len(ids) == len(set(ids))
        assert all(b["op"] in {"==", "<", "<=", ">", ">="} for b in body.get("bars", []))
