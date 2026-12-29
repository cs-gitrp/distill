"""Langfuse exports, made up in the shapes its documentation gives, turned into lines."""

import json
import math

import pytest
from distill_sdk.__main__ import main
from distill_sdk.langfuse import Report, turned

ASKED = [{"role": "user", "content": "May I keep a dog?"}]
ANSWERED = {"role": "assistant", "content": "Only with a written yes."}

# observations_v2/ of the blob storage export: snake_case, texts as JSON in a text, times in UTC without saying so
STORED = {
    "id": "o1", "trace_id": "t1", "type": "GENERATION", "start_time": "2026-12-20 10:00:00.250000",
    "end_time": "2026-12-20 10:00:01.750000", "name": "answer", "level": "DEFAULT", "input": json.dumps(ASKED),
    "output": json.dumps(ANSWERED), "provided_model_name": "big",
    "model_parameters": json.dumps({"temperature": 0.2, "max_tokens": "inf", "top_p": 1}),
    "usage_details": {"input": 60, "input_cached_tokens": 40, "output": 9, "output_reasoning_tokens": 1, "total": 110},
    "user_id": "u1", "session_id": "s1", "tags": ["x"], "prompt_name": "",
}  # fmt: skip
# the API and the export button: camelCase
ASKED_FOR = {
    "id": "o1", "traceId": "t1", "type": "GENERATION", "startTime": "2026-12-20T10:00:00.250Z",
    "endTime": "2026-12-20T10:00:01.750Z", "name": "answer", "level": "DEFAULT", "input": ASKED, "output": ANSWERED,
    "providedModelName": "big", "modelParameters": {"temperature": 0.2, "top_p": 1},
    "usageDetails": {"input": 60, "input_cached_tokens": 40, "output": 10}, "userId": "u1", "sessionId": "s1",
}  # fmt: skip
LINE = {
    "id": "o1", "at": "2026-12-20T10:00:00.250000+00:00",
    "request": {"model": "big", "temperature": 0.2, "top_p": 1, "messages": ASKED},
    "response": {
        "choices": [{"message": ANSWERED, "finish_reason": "not_recorded"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    },
    "run": "t1", "task": "answer", "user": "u1", "conversation": "s1", "total_ms": 1500.0,
}  # fmt: skip
WITHOUT_TRACE = {k: v for k, v in ASKED_FOR.items() if k not in ("userId", "sessionId")}
TRACE = {
    "id": "t1",
    "timestamp": "2026-12-20T10:00:00Z",
    "userId": "u1",
    "sessionId": "s1",
    "input": "x",
    "output": "y",
}


@pytest.fixture
def turn(tmp_path):
    def run(*texts):
        report, paths = Report(), []
        for n, text in enumerate(texts):
            paths.append(tmp_path / f"{n}.json")
            paths[-1].write_text(text, encoding="utf-8")
        return list(turned(paths, report)), report

    return run


@pytest.mark.parametrize(
    "files",
    [
        [json.dumps(STORED) + "\n"],
        [json.dumps([ASKED_FOR], indent=2)],
        [json.dumps({"data": [ASKED_FOR], "meta": {"cursor": "x"}})],
        [json.dumps({"trace": TRACE, "observations": [WITHOUT_TRACE]}, indent=2)],
        [json.dumps(TRACE | {"observations": [WITHOUT_TRACE]}, indent=2)],
        [json.dumps(WITHOUT_TRACE) + "\n", json.dumps(TRACE) + "\n"],  # the older export: two files
    ],
    ids=["blob storage", "export button", "API", "trace", "older trace", "two files"],
)
def test_every_shape_gives_the_same_line(turn, files):
    lines, report = turn(*files)
    assert lines == [LINE] and (report.calls, report.others) == (1, 0)


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"input": "Tell me a joke"}, "their input is not a list of chat messages"),
        ({"input": ""}, "their input is not in the export"),
        ({"output": None}, "their output is not in the export"),
        ({"level": "ERROR"}, "they failed, and the export does not say how"),
        ({"startTime": None}, "they do not say when they were made"),
    ],
)
def test_what_can_not_be_turned_is_counted_and_said(turn, changes, why):
    lines, report = turn(json.dumps([ASKED_FOR | changes, ASKED_FOR, ASKED_FOR | {"type": "TOOL"}]))
    assert len(lines) == 1 and f"1 calls left out: {why}" in str(report)
    assert "1 other observations" in str(report) and "documents" in str(report)


def test_an_answer_is_what_the_export_says_and_no_more(turn):
    calls = [{"id": "1", "type": "function", "function": {"name": "find", "arguments": "{}"}}]
    tools = [{"type": "function", "function": {"name": "find"}}]
    whole = {"choices": [{"message": ANSWERED, "finish_reason": "stop"}]}
    lines, report = turn(
        "\n".join(
            json.dumps(ASKED_FOR | x)
            for x in (
                {"output": "Yes."},
                {"output": '{"ok":  true}'},  # the text as it was, although it is JSON
                {"output": {"ok": True}},
                {"output": {"role": "assistant", "content": None, "tool_calls": calls}},
                {"output": whole},
                {"output": [ANSWERED, ANSWERED]},
                {"modelParameters": {"max_tokens": 10}},
                {"input": {"messages": ASKED, "tools": tools}, "name": "OpenAI-generation", "promptName": "p"},
                {"usageDetails": {}, "userId": None, "sessionId": None},
            )
        )
    )
    said = [(c["message"].get("content"), c["finish_reason"]) for x in lines for c in x["response"]["choices"]]
    text = ANSWERED["content"]
    assert said[:4] == [
        ("Yes.", "not_recorded"), ('{"ok":  true}', "not_recorded"), ('{"ok": true}', "not_recorded"),
        (None, "tool_calls"),
    ]  # fmt: skip
    assert said[4:8] == [(text, "stop"), (text, "not_recorded"), (text, "not_recorded"), (text, "length")]
    assert lines[7]["request"]["tools"] == tools and lines[7]["task"] == "p"
    assert lines[8]["response"]["usage"] == {} and "user" not in lines[8]
    assert report.rewritten == 1 and "1 of the lines name no user" in str(report)


@pytest.mark.parametrize(
    ("said", "usage"),
    [
        ({"usageDetails": {"input": "60", "input_cached_tokens": "40", "output": "10"}}, (100, 10)),
        ({"usageDetails": {"input": 60.0, "output": 10.0}}, (60, 10)),
        ({"usageDetails": {}, "usage": {"input": 60, "output": 10, "unit": "TOKENS"}}, (60, 10)),
        ({"usageDetails": {}, "promptTokens": 60, "completionTokens": 10}, (60, 10)),
        ({"usageDetails": {"prompt_tokens": 60, "completion_tokens": 10}}, (60, 10)),
        ({"usageDetails": {"promptTokens": 60, "completionTokens": 10}}, (60, 10)),
        ({"usageDetails": {"input": 60, "input_cost": 7, "output": 10, "outputCost": "3"}}, (60, 10)),
        ({"usageDetails": {"input": 60}, "usage": {"output": 10}}, (60, 10)),
        ({"usageDetails": {"input": 0, "output": 0}, "usage": {"input": 9, "output": 9}}, (0, 0)),
        ({"usageDetails": {}, "usage": {"input": 600, "output": 100, "unit": "CHARACTERS"}}, ()),
        ({"usageDetails": {"input_cost": 7, "output_cost": 3}}, ()),
        ({"usageDetails": {"input": "many", "output": True}, "usage": None}, ()),
        ({"usageDetails": None}, ()),
    ],
)
def test_tokens_are_counted_wherever_an_export_has_them(turn, said, usage):
    lines, report = turn(json.dumps([ASKED_FOR | said, ASKED_FOR]))
    assert lines[0]["response"]["usage"] == dict(zip(("prompt_tokens", "completion_tokens"), usage, strict=False))
    assert ("1 of the lines do not say how many tokens they took" in str(report)) == (not usage)


def test_settings_and_calls_of_every_age(turn):
    shape = {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}}
    pick = {"type": "function", "function": {"name": "find"}}
    old = {"name": "find", "arguments": '{"a": 1}'}
    choice = {"message": {"content": None, "function_call": old}, "finish_reason": "function_call"}
    lines, report = turn(
        json.dumps(
            [
                ASKED_FOR | {"modelParameters": {"response_format": json.dumps(shape), "tool_choice": "auto"}},
                ASKED_FOR | {"input": {"messages": ASKED, "response_format": shape, "tool_choice": pick, "seed": 1}},
                ASKED_FOR | {"modelParameters": {"response_format": "", "tool_choice": 3, "temperature": math.nan}},
                ASKED_FOR | {"input": {"messages": ASKED, "functions": [{"name": "find"}]}},
                ASKED_FOR | {"output": {"role": "assistant", "content": None, "function_call": old}},
                ASKED_FOR | {"output": {"choices": [choice]}},
                ASKED_FOR | {"output": {"content": "Yes."}},
                ASKED_FOR | {"output": {"content": "Yes.", "score": 3}},
            ]
        )
    )
    asked, said = [x["request"] for x in lines], [x["response"]["choices"][0] for x in lines]
    assert (asked[0]["response_format"], asked[0]["tool_choice"]) == (shape, "auto")
    assert (asked[1]["response_format"], asked[1]["tool_choice"], asked[1]["seed"]) == (shape, pick, 1)
    assert asked[2].keys() == {"model", "messages"} and asked[3]["tools"] == [pick]
    call = {"id": "call_1", "type": "function", "function": old}
    assert said[4]["message"] == {"role": "assistant", "tool_calls": [call]} and said[4] == said[5]
    assert said[4]["finish_reason"] == "tool_calls" and said[6]["message"] == {"role": "assistant", "content": "Yes."}
    assert said[7]["message"]["content"] == '{"content": "Yes.", "score": 3}' and report.rewritten == 1  # data


@pytest.mark.parametrize("damaged", [[1], [3, 5], [*range(2, 14)]])
def test_lines_that_can_not_be_read_are_named(tmp_path, capsys, damaged):
    bad = [b'{"id": "o', b'{"id": "\xff"}', b"3", b"<html>"]
    good = json.dumps(ASKED_FOR).encode()
    export, out = tmp_path / "e.jsonl", tmp_path / "calls.jsonl"
    export.write_bytes(b"\n".join(bad[n % 4] if n in damaged else good for n in range(1, 16)))
    assert main(["langfuse", str(export), "--out", str(out)]) == 0
    named = ", ".join(map(str, damaged[:10])) + (", ..." if len(damaged) > 10 else "")
    said = capsys.readouterr().err
    assert f"{len(damaged)} lines of e.jsonl can't be read, and are left out (line {named})" in said
    assert len(out.read_bytes().splitlines()) == 15 - len(damaged)


def test_what_was_there_stays_when_it_fails(tmp_path, capsys):
    export, out = tmp_path / "e.jsonl", tmp_path / "calls.jsonl"
    out.write_bytes(b"old\n")
    export.write_bytes(b'{"id": \n')
    assert main(["langfuse", str(export), "--out", str(out)]) == 1 and "nothing in it" in capsys.readouterr().err
    assert main(["langfuse", str(tmp_path / "none.json"), "--out", str(out)]) == 1
    assert out.read_bytes() == b"old\n" and sorted(p.name for p in tmp_path.iterdir()) == ["calls.jsonl", "e.jsonl"]
    export.write_text(json.dumps(ASKED_FOR), encoding="utf-8")
    assert main(["langfuse", str(export), "--out", str(out)]) == 0 and b"old" not in out.read_bytes()


def test_the_export_is_never_written_over(tmp_path, capsys):
    export = tmp_path / "e.json"
    export.write_text(json.dumps([ASKED_FOR]), encoding="utf-8")
    (tmp_path / "sub").mkdir()
    for same in (export, tmp_path / "sub" / ".." / "e.json"):
        assert main(["langfuse", str(export), "--out", str(same)]) == 1
        assert "written over" in capsys.readouterr().err and json.loads(export.read_bytes()) == [ASKED_FOR]


def test_the_command_writes_what_any_terminal_leaves_alone(tmp_path, capsysbinary):
    export = tmp_path / "e.json"
    export.write_text(json.dumps([ASKED_FOR | {"output": "हाँ, Räume"}]), encoding="utf-8")
    assert main(["langfuse", str(export), "--out", str(tmp_path / "calls.jsonl")]) == 0
    assert main(["langfuse", str(export)]) == 0
    out, err = capsysbinary.readouterr()
    assert out == (tmp_path / "calls.jsonl").read_bytes() and out.isascii() and b"1 calls turned" in err
    assert json.loads(out)["response"]["choices"][0]["message"]["content"] == "हाँ, Räume"


@pytest.mark.parametrize("text", [b"<html>", b"\xff\xfe{", b""])
def test_a_file_that_is_no_export(tmp_path, capsys, text):
    (tmp_path / "e.json").write_bytes(text)
    assert main(["langfuse", str(tmp_path / "e.json")]) == 1
    assert "not an export" in capsys.readouterr().err
    assert main(["langfuse", str(tmp_path / "nothing.json")]) == 1


def test_the_key_is_only_taken_from_the_environment(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("DISTILL_API_KEY", raising=False)
    assert main(["import", str(tmp_path / "calls.jsonl"), "--base-url", "http://127.0.0.1:9"]) == 1
    assert "DISTILL_API_KEY" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["import", "calls.jsonl", "--base-url", "http://127.0.0.1:9", "--api-key", "dk"])
