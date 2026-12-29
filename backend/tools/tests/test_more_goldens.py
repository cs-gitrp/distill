"""More questions for an exam that nobody has sat yet: they are recorded alone, and the finished set only grows by them.

The jobs' own code runs here on made-up data. Only the model, the installing and the name finder are replaced."""

import hashlib
import json
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[3]
KAGGLE = ROOT / "backend" / "learning" / "kaggle"
PROMPT = json.loads((ROOT / "evals" / "must_pass" / "documind-rewrite.json").read_text(encoding="utf-8"))["prompt"]
START = time.time() - 5000  # the store forgets what is older than 90 days
TEACHER = "gpt-oss-20b-MXFP4.gguf"
WORDS = [
    f"{a}{b}" for a in ("ka", "lo", "mi", "ne", "pu", "ra", "so", "ti") for b in ("bad", "den", "fim", "gor", "hul")
]


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def job(name, tmp, **settings):
    """The code of a job as [(file it writes or "", code)], with its folders moved below `tmp`."""
    source = (KAGGLE / f"{name}.py").read_text(encoding="utf-8")
    for key, value in settings.items():
        source, n = re.subn(rf"^{key} = .*$", f"{key} = {value!r}", source, flags=re.M)
        assert n == 1
    for theirs, ours in {"/kaggle/input": "input", "/kaggle/working": "working", "/tmp/w": "w"}.items():  # noqa: S108
        source = source.replace(theirs, (tmp / ours).as_posix())
    parts = [p.partition("\n") for p in re.split(r"^# %%", source, flags=re.M)[1:] if "[markdown]" not in p[:15]]
    return [(head.partition("file: ")[2].strip(), code) for head, _, code in parts]


# the recording


def chosen_documents(tmp, **settings):
    """What the recording job would fetch, without fetching it."""
    cell = next(code for _, code in job("documind_traffic", tmp, **settings) if "MORE_EXAM = {" in code)
    space = {"ONLY_EXAM": False, "ROUND": 1, "GPUS": 2, "SCRIPT": False} | settings
    exec(cell.partition('folder = W / "docs"')[0], space)  # noqa: S102 (our own job)
    return space


def test_more_goldens_are_about_documents_that_nothing_else_uses(tmp_path):
    first, second = chosen_documents(tmp_path, ROUND=1), chosen_documents(tmp_path, ROUND=2)
    more = chosen_documents(tmp_path, ROUND=2, ONLY_EXAM=True)
    used = first["ALL"] | second["ALL"]
    assert len(used) == 35 and len(more["ALL"]) == 8 and more["LATE"] == 0
    assert more["ALL"] == more["EXAM"] and not more["DOCS"]
    assert not more["ALL"].keys() & used.keys()
    assert not {url for _, url in more["ALL"].values()} & {url for _, url in used.values()}
    assert all(url.startswith("https://") and ".gov/" in url and " " not in k for k, (_, url) in more["ALL"].items())
    assert (second["LATE"], len(second["EXAM"]), first["EXAM"]) == (0.43, 8, {})  # as they were


def test_only_the_second_round_gets_more_goldens(tmp_path):
    settings = "\n".join(code for _, code in job("documind_traffic", tmp_path, ONLY_EXAM=True)[:2])
    with pytest.raises(SystemExit, match="follow-ups of round 2"):
        exec(settings, {})  # noqa: S102 (our own job)


def test_every_conversation_is_a_golden_and_no_line_of_it_is_printed(tmp_path, monkeypatch, capsys):
    files = dict(job("documind_traffic", tmp_path))
    stand_in, w = {"__name__": "script"}, tmp_path / "w"
    exec(files[f"{w.as_posix()}/script.py"], stand_in)  # noqa: S102 (our own job)
    w.mkdir()
    (tmp_path / "working").mkdir()
    r = random.Random(1)
    text = " ".join(f"The {' '.join(r.choices(WORDS, k=9))} is {i} days." for i in range(300))
    (w / "all.json").write_text(json.dumps([{"id": k, "title": k, "text": text} for k in ("pests", "abroad")]))

    def answer(request):
        prompt = json.loads(request.content)["messages"][0]["content"]
        chat = prompt.startswith("Write a realistic chat")
        said = stand_in["chat"](prompt, random.Random(prompt)) if chat else stand_in["notes"](prompt)
        return httpx.Response(200, json={"choices": [{"message": {"content": said}}]})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **_: real(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(sys, "argv", ["dialogues.py", "60", "2026", "4", "60"])
    for key, value in {"ROUND": "2", "LATE": "0.0", "EXAM": "pests abroad"}.items():
        monkeypatch.setenv(key, value)
    exec(files[f"{w.as_posix()}/dialogues.py"], {})  # noqa: S102 (our own job)

    talks = [json.loads(line) for line in (tmp_path / "working" / "dialogues.jsonl").open(encoding="utf-8")]
    asks = [json.loads(line) for line in (w / "asks.jsonl").open(encoding="utf-8")]
    assert len(asks) == len(talks) >= 50 and {a["part"] for a in asks} == {"golden"}
    assert all(a["question"] == t["turns"][-1][1] and t["meant"] for a, t in zip(asks, talks, strict=True))
    assert {a["person"].partition("-")[0] for a in asks} == {"p2026"}
    assert {a["source"] for a in asks} == {"pests", "abroad"}
    told = capsys.readouterr().out
    assert f"{len(talks)} of 60 asked for, 60 planned" in told
    assert not any(t["turns"][-1][1] in told or t["meant"] in told for t in talks)


def test_the_job_prints_the_first_rewrites_only_when_they_are_no_exam(tmp_path):
    last = job("documind_traffic", tmp_path)[-1][1]
    assert "for c in [] if ONLY_EXAM else again[:3]:" in last and last.count("request_body") == 2


# the set


def call(n, question, said, person):
    """One recorded rewrite, as the gateway wrote it."""
    asked = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": PROMPT.format(history=said, question=question)}],
    }
    reply = json.dumps({"question": f"{question} In full, {n}?", "asks_for_opinion": False})
    choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}
    return {
        "request_id": f"r{n}", "tenant": "synthetic", "app": "documind", "at": START + n, "endpoint": "chat",
        "model": "openai/gpt-oss-20b", "route": "original", "status": 200, "streamed": False, "completed": True,
        "total_ms": 1.0, "upstream_ms": 1.0, "overhead_ms": 0.1, "first_byte_ms": 1.0, "keep": "content",
        "run_id": f"d1-{n}-1", "task": "rewrite", "usage_tail": "",
        "links": {"user": f"u{person}", "conversation": f"c{n}", "sources": []},
        "request_body": json.dumps(asked), "response_body": json.dumps({"choices": [choice]}),
    }  # fmt: skip


def talk(n):
    r = random.Random(n)
    return f"user: {' '.join(r.choices(WORDS, k=40))}\n", f"And what about {' '.join(r.choices(WORDS, k=7))}?"


def recording(numbers, seed=1, **changes):
    rows = []
    for n in numbers:
        said, question = changes.get(f"n{n}") or talk(n)
        rows.append(call(n, question, said, person=n) | {"run_id": f"d{seed}-{n}-1"})
    return rows


def put(folder, rows, parts, about=None):
    folder.mkdir(parents=True)
    (folder / "rewrites.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "parts.json").write_text(json.dumps(parts))
    if about is not None:
        (folder / "about.json").write_text(json.dumps(about))


ABOUT = {
    "model": f"ggml-org/gpt-oss-20b-GGUF/{TEACHER}",
    "part": "followups",
    "round": 2,
    "only_exam": True,
    "finished": True,
}


@pytest.fixture
def kaggle(tmp_path, monkeypatch):
    """The finished set of round 2, attached, and a way to run the whole job next to it."""
    monkeypatch.setattr("distill_learning.names.NameFinder", lambda: finds)
    first = tmp_path / "first"
    rows = recording(range(100), n3=("user: Rohan Sharma asked about the lodger.\n", "And what does he owe by then?"))
    put(first / "in", rows, {r["run_id"]: part_of(int(r["request_id"][1:])) for r in rows})
    (first / "in" / "spent.jsonl").write_text(json.dumps({"prompt": json.loads(rows[90]["request_body"])["messages"]}))
    (first / "working").mkdir()
    store = dict(job("rewrite_prepare", first))[f"{(first / 'w').as_posix()}/store.py"]
    monkeypatch.setattr(sys, "argv", ["store.py", str(first / "in"), str(ROOT), "0.34", "0.08", TEACHER])
    exec(store, {})  # noqa: S102 (our own job)
    made = first / "working" / "dataset.json"
    made.write_text(json.dumps(json.loads(made.read_text()) | {"round": 2, "teacher": TEACHER}))
    (tmp_path / "input").mkdir()
    (first / "working").rename(tmp_path / "input" / "set")

    def fake(cmd, **_):
        out = "abc123\n" if "rev-parse" in cmd else ""
        if "store.py" in cmd:
            args = shlex.split(cmd.replace("\\", "/"))[1:]
            args[2] = str(ROOT)
            monkeypatch.setattr(sys, "argv", args)
            exec(Path(args[0]).read_text(encoding="utf-8"), {})  # noqa: S102 (our own job)
        return SimpleNamespace(returncode=0, stdout=out)

    def run(rows, parts=None, about=ABOUT, later=(), **settings):
        if later:
            put(tmp_path / "input" / "later", later, {r["run_id"]: "golden" for r in later}, about)
        put(tmp_path / "input" / "more", rows, parts or {r["run_id"]: "golden" for r in rows}, about)
        (tmp_path / "working").mkdir()
        monkeypatch.setattr(subprocess, "run", fake)
        space = {}
        for path, code in job("rewrite_prepare", tmp_path, **settings):
            if path:
                Path(path).write_text(code, encoding="utf-8")
            else:
                exec(code, space)  # noqa: S102 (our own job)
        return tmp_path / "input" / "set", tmp_path / "working"

    return run


def finds(text):
    at = text.find("Rohan Sharma")
    return [] if at < 0 else [(at, at + len("Rohan Sharma"))]


def part_of(n):
    return "train" if n < 70 else "dev" if n < 80 else "golden"


def lines(folder, part):
    return (folder / f"{part}.jsonl").read_bytes().splitlines()


def test_the_exam_grows_and_the_rest_stays_as_it_was(kaggle):
    was, now = kaggle(recording(range(100, 130), seed=2026))
    old, new = (json.loads((f / "dataset.json").read_text()) for f in (was, now))
    for part in ("train", "dev"):  # also where the scrubber put another name in, by a key that nobody kept
        assert lines(now, part) == lines(was, part)
    assert b"Rohan" not in b"".join(lines(now, "train")) and b"owe by then" in b"".join(lines(now, "train"))
    assert lines(now, "golden")[:20] == lines(was, "golden") and len(lines(now, "golden")) == 50
    assert new["id"] != old["id"] and (new["round"], new["teacher"]) == (2, TEACHER)
    assert new["rows"] == {"train": 70, "dev": 10, "golden": 50} and new["removed"] == {}
    assert new["before"]["id"] == old["id"] and new["before"]["added"] == 30
    assert new["before"]["left"] == {"train": 0, "dev": 0, "golden": 0}
    assert new["files"]["train.jsonl"] == sha(was / "train.jsonl") != new["files"]["golden.jsonl"]


def test_what_repeats_a_new_golden_or_holds_its_question_leaves_training(kaggle):
    said, question = talk(5)
    other, held = talk(110)[0], talk(6)[1]
    copy, holds = (said + "assistant: yes.\n", question), (other, held)
    was, now = kaggle(recording(range(100, 130), seed=2026, n105=copy, n110=holds))
    new = json.loads((now / "dataset.json").read_text())
    gone = {json.loads(x)["request_id"] for x in set(lines(was, "train")) - set(lines(now, "train"))}
    assert gone == {"r5", "r6"} and set(lines(now, "train")) < set(lines(was, "train"))
    assert new["before"]["left"] == {"train": 2, "dev": 0, "golden": 0} and new["before"]["added"] == 30
    assert sum(n for why, n in new["removed"].items() if why.startswith("train")) == 2


def test_a_new_question_that_repeats_an_old_golden_is_not_counted_twice(kaggle):
    said, question = talk(95)
    was, now = kaggle(recording(range(100, 130), seed=2026, n105=(said + "assistant: yes.\n", question)))
    new = json.loads((now / "dataset.json").read_text())
    assert lines(now, "golden")[:20] == lines(was, "golden")
    assert new["before"]["added"] == 29 and new["removed"] == {"golden: near copy": 1}


def test_it_can_be_recorded_in_two_goes(kaggle):
    _, now = kaggle(recording(range(100, 110), seed=2026), later=recording(range(110, 125), seed=2027))
    assert json.loads((now / "dataset.json").read_text())["before"]["added"] == 25


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"seed": 1}, "seed that was used before"),
        ({"part": "train"}, "aren't new goldens"),
        ({"about": ABOUT | {"model": "none/scripted"}}, "another teacher"),
        ({"about": ABOUT | {"finished": False}}, "cut off"),
        ({"at": START - 5000}, "learn from what came after its exam"),
    ],
    ids=["old people", "to learn from", "a script", "cut off", "older than training"],
)
def test_it_stops_when_it_would_not_be_the_same_exam(kaggle, change, why):
    numbers = range(100, 110) if "seed" not in change else range(90, 100)
    rows = [r | ({"at": change["at"]} if "at" in change else {}) for r in recording(numbers, change.get("seed", 2026))]
    with pytest.raises((SystemExit, ValueError), match=why):
        kaggle(rows, {r["run_id"]: change.get("part", "golden") for r in rows}, change.get("about", ABOUT))


def test_a_rehearsal_may_come_from_a_script_and_says_so(kaggle):
    _, now = kaggle(recording(range(100, 110), 2026), about=ABOUT | {"model": "none/scripted"}, REHEARSAL=True)
    assert json.loads((now / "dataset.json").read_text())["teacher"] == "scripted"


# the scores


def test_an_exam_of_two_recordings_is_scored_with_the_conversations_and_documents_of_both(tmp_path):
    source = "\n".join(code for _, code in job("rewrite_score", tmp_path, PART="golden"))
    steps = [
        source[source.index(a) : source.index(b)]
        for a, b in (("named = ", "DATASET = "), ("talks = [", "rows = ["), ('(W / "docs")', '(W / "indexes").mkdir'))
    ]
    for name, talks in {"first": ("d1-0", "d1-1"), "more": ("d2026-0",)}.items():
        docs = tmp_path / "input" / name / "docs"
        docs.mkdir(parents=True)
        (docs / f"{name}.pdf").write_text(name)
        (docs / "both.pdf").write_text("the same")
        (docs.parent / "dialogues.jsonl").write_text("".join(json.dumps({"id": t}) + "\n" for t in talks))
    (tmp_path / "w").mkdir()

    def look():
        space = {"PART": "golden", "W": tmp_path / "w", "json": json, "shutil": shutil, "sha": sha}
        space["FILES"] = [p for p in (tmp_path / "input").rglob("*") if p.is_file()]
        for step in steps:
            exec(step, space)  # noqa: S102 (our own job)
        return set(space["dialogues"])

    assert look() == {"d1-0", "d1-1", "d2026-0"}
    assert {p.name for p in (tmp_path / "w" / "docs").iterdir()} == {"first.pdf", "more.pdf", "both.pdf"}
    (tmp_path / "input" / "more" / "docs" / "both.pdf").write_text("this year's")
    with pytest.raises(SystemExit, match="different versions"):
        look()
    (tmp_path / "input" / "more" / "dialogues.jsonl").write_text(json.dumps({"id": "d1-0"}) + "\n")
    with pytest.raises(SystemExit, match="the same name"):
        look()
