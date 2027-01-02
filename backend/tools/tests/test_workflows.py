"""What runs on GitHub's machines is named by its content, not by a tag that its owner can move."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


def test_every_action_is_pinned_by_its_hash_and_says_which_version_that_is():
    used = [(p.name, line.strip()) for p in WORKFLOWS for line in p.read_text("utf-8").splitlines() if "uses:" in line]
    assert len(used) > 20
    loose = [u for u in used if not re.search(r"uses: [\w./-]+@[0-9a-f]{40} # v\d+(\.\d+)+$", u[1])]
    assert not loose


def test_every_image_is_pinned_by_its_hash():
    text = "\n".join(p.read_text("utf-8") for p in [*WORKFLOWS, *ROOT.glob("deploy/**/Dockerfile")])
    images = re.findall(r"^FROM (\S+)|docker run [^\n]*?((?:ghcr\.io|docker\.io|quay\.io)/\S+)", text, re.M)
    assert images and all(re.search(r"@sha256:[0-9a-f]{64}$", a or b) for a, b in images)


def test_no_workflow_may_write_unless_it_says_so():
    for p in WORKFLOWS:
        assert re.search(r"^permissions:\n  contents: read$", p.read_text("utf-8"), re.M), p.name


def test_the_model_that_reads_raw_text_is_fixed_too():
    for p in ("learning/src/distill_learning/names.py", "tools/save_findings.py"):
        loads = re.findall(r"GLiNER\.from_pretrained\((.*?)\)", (ROOT / "backend" / p).read_text("utf-8"))
        assert loads == ["MODEL, revision=REVISION"], p
