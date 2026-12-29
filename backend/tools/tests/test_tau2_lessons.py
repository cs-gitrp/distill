import importlib.util
import json
from pathlib import Path

import pytest
from distill_envs.tau2 import code

BACKEND = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tau2_lessons", BACKEND / "tools" / "tau2_lessons.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

EASY, HARD = "[mms_issue]bad_vpn|data_mode_off[PERSONA:Easy]", "[service_issue]contract_end_suspension[PERSONA:Hard]"
SYSTEM, HELLO = {"role": "system", "content": "Help."}, {"role": "assistant", "content": "Hi!"}


def record(folder, runs, part="train", finished=True, model="gpt-oss-20b"):
    """What the playing job leaves: `runs` are (run, task, solved, replies of the agent)."""
    calls, marks = [], []
    for at, (run, task, solved, replies) in enumerate(runs):
        messages = [SYSTEM, HELLO, {"role": "user", "content": f"My phone is dead, says {run}"}]
        for i, text in enumerate(replies):
            reply = {"role": "assistant", "content": text}
            calls.append({
                "request_id": f"{run}-{i}", "tenant": "synthetic", "app": "tau2", "at": 1000.0 + 10 * at + i,
                "endpoint": "chat", "model": model, "route": "original", "status": 200, "streamed": False,
                "completed": True, "total_ms": 5.0, "upstream_ms": 4.0, "overhead_ms": 1.0, "first_byte_ms": 4.0,
                "keep": "content", "run_id": run, "task": "telecom", "links": {}, "host": "127.0.0.1",
                "request_body": json.dumps({"model": model, "messages": messages, "tools": []}),
                "response_body": json.dumps({"choices": [{"message": reply, "finish_reason": "stop"}]}),
            })  # fmt: skip
            messages = [*messages, reply, {"role": "user", "content": "And now?"}]
        marks.append({"run_id": run, "task": task, "trial": 0, "solved": solved, "agent_turns": len(replies)})
    folder.mkdir()
    for name, rows in (("calls", calls), ("marks", marks)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    about = dict.fromkeys(("same", "who", "tau2", "distill", "agent", "customer"), "x")
    (folder / "about.json").write_text(json.dumps(about | {"part": part, "finished": finished}))
    return folder


def test_only_solved_conversations_teach_and_every_turn_of_them(tmp_path):
    runs = [("a", EASY, True, ["Reboot it.", "Good."]), ("b", HARD, False, ["No idea."]), ("c", HARD, True, ["Pay."])]
    report = tool.main(record(tmp_path / "in", runs), tmp_path / "out")
    rows = [json.loads(line) for line in (tmp_path / "out" / "lessons.jsonl").read_text().splitlines()]
    assert [(r["run_id"], [r["messages"][i]["content"] for i in r["mine"]]) for r in rows] == [
        ("a", ["Reboot it.", "Good."]),
        ("c", ["Pay."]),
    ]
    assert (report["lessons"], report["turns"], report["conversations"], report["tasks_with_a_lesson"]) == (2, 3, 3, 2)
    assert report["taught_by"][0]["model"] == "gpt-oss-20b"


def test_the_same_recording_gives_the_same_set(tmp_path):
    runs = [("a", EASY, True, ["Reboot it."])]
    ids = [tool.main(record(tmp_path / f"in{i}", runs), tmp_path / f"out{i}")["id"] for i in range(2)]
    assert ids[0] == ids[1]


def test_a_conversation_with_a_lost_call_is_left_out_and_counted(tmp_path):
    where = record(tmp_path / "in", [("a", EASY, True, ["Reboot it.", "Good."]), ("c", HARD, True, ["Pay."])])
    calls = (where / "calls.jsonl").read_text().splitlines(keepends=True)
    (where / "calls.jsonl").write_text("".join(calls[1:]))
    report = tool.main(where, tmp_path / "out")
    assert (report["lessons"], report["solved_but_not_recorded_whole"]) == (1, 1)


@pytest.mark.parametrize("more", [{"part": "exam"}, {"part": "practice"}, {"finished": False}])
def test_only_a_finished_recording_of_the_training_tasks_may_teach(tmp_path, more):
    with pytest.raises(SystemExit):
        tool.main(record(tmp_path / "in", [("a", EASY, True, ["Reboot it."])], **more), tmp_path / "out")


def test_an_exam_task_that_got_in_stops_everything(tmp_path, monkeypatch):
    listed = json.loads((tool.ROOT / "evals" / "exclusions" / "tau2" / "telecom.json").read_text())["troubles"]
    assert len(listed) == 40 and code(EASY) not in listed
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    (tmp_path / "evals" / "exclusions" / "tau2").mkdir(parents=True)
    (tmp_path / "evals" / "exclusions" / "tau2" / "telecom.json").write_text(json.dumps({"troubles": [code(EASY)]}))
    with pytest.raises(ValueError, match="1 of these tasks are in the exam"):
        tool.main(record(tmp_path / "in", [("a", EASY, True, ["Reboot it."])]), tmp_path / "out")


def test_a_teacher_without_terms_may_not_teach(tmp_path):
    from distill_evals.teachers import Refused

    where = record(tmp_path / "in", [("a", EASY, True, ["Reboot it."])], model="secret-model")
    with pytest.raises(Refused):
        tool.main(where, tmp_path / "out")
