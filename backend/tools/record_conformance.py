"""Record 100 real requests and the providers' own replies, for the gateway conformance test.

25 request shapes times 4 free models: streaming, tools, structured output, long and non-English text, and errors.
Replies are kept as the bytes that arrived, with the chunk sizes. Rate-limited calls are retried later, never recorded.

    python tools/record_conformance.py <env file>
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

TARGET = Path(__file__).resolve().parents[2] / "evals" / "conformance" / "recorded.jsonl"
GROQ = ("https://api.groq.com/openai/v1", "GROQ_API_KEY")
GEMINI = ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY")
MODELS = [
    (*GROQ, "openai/gpt-oss-20b"),
    (*GROQ, "openai/gpt-oss-120b"),
    (*GROQ, "qwen/qwen3.8-27b"),
    (*GEMINI, "gemini-3.5-flash-lite"),
]
KEEP_HEADERS = ("content-type", "x-request-id", "retry-after")


def user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def tool(name: str, field: str) -> dict[str, Any]:
    schema = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
    return {"type": "function", "function": {"name": name, "description": f"{name} by {field}", "parameters": schema}}


WEATHER, TIME = tool("get_weather", "city"), tool("get_time", "city")
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Pune"}'}}
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "people": {"type": "integer"}},
    "required": ["city", "people"],
    "additionalProperties": False,
}
JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": SCHEMA}}
ASK_CITY = [user("Give a city and its rough population as JSON with keys city and people.")]
SHAPES: dict[str, dict[str, Any] | str] = {
    "plain": {"messages": [user("Say hello in five words.")]},
    "system": {"messages": [{"role": "system", "content": "Answer in one word."}, user("Capital of Japan?")]},
    "turns": {"messages": [user("I like tea."), {"role": "assistant", "content": "Noted."}, user("What do I like?")]},
    "hindi": {"messages": [user("एक वाक्य में बताओ कि बारिश क्यों होती है।")]},
    "hinglish": {"messages": [user("Bhai, chai kaise banate hain? Ek line mein.")]},
    "sampling": {"messages": [user("Pick a colour.")], "temperature": 0.9, "top_p": 0.8, "seed": 7},
    "stop": {"messages": [user("Count: one, two, three, four, five.")], "stop": ["three"]},
    "cut_short": {"messages": [user("Tell a long story about a river.")], "max_tokens": 12},
    "long_input": {"messages": [user("Reply OK. " + "The copper pipe is warm. " * 60)]},
    "stream": {"messages": [user("Name three metals.")], "stream": True},
    "stream_usage": {"messages": [user("Name a bird.")], "stream": True, "stream_options": {"include_usage": True}},
    "stream_hindi": {"messages": [user("तीन फलों के नाम लिखो 🍎")], "stream": True},
    "tool": {"messages": [user("Weather in Pune?")], "tools": [WEATHER]},
    "tool_stream": {"messages": [user("Weather in Pune?")], "tools": [WEATHER], "stream": True},
    "tools_parallel": {"messages": [user("Weather and time in Delhi? Call both tools.")], "tools": [WEATHER, TIME]},
    "tool_required": {"messages": [user("Hi")], "tools": [WEATHER], "tool_choice": "required"},
    "tool_none": {"messages": [user("Hi")], "tools": [WEATHER], "tool_choice": "none"},
    "tool_result": {
        "messages": [
            user("Weather in Pune?"),
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 24}'},
        ],
        "tools": [WEATHER],
    },
    "json_object": {"messages": ASK_CITY, "response_format": {"type": "json_object"}},
    "json_schema": {"messages": ASK_CITY, "response_format": JSON_SCHEMA},
    "logprobs": {"messages": [user("Hi")], "logprobs": True, "top_logprobs": 2},
    "bad_model": {"messages": [user("Hi")], "model": "no-such-model"},
    "bad_role": {"messages": [{"role": "nobody", "content": "Hi"}]},
    "no_messages": {"messages": []},
    "broken_json": '{"model": "x", "messages": [',
}


def record(client: httpx.Client, key: str, model: str, name: str) -> dict[str, Any]:
    shape = SHAPES[name]
    body = (
        shape
        if isinstance(shape, str)
        else json.dumps({"model": model, "max_tokens": 200, **shape}, ensure_ascii=False)
    )
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept-Encoding": "identity"}
    for _ in range(12):
        with client.stream("POST", "/chat/completions", content=body.encode(), headers=headers) as r:
            chunks = [c for c in r.iter_raw() if c]
            if r.status_code != 429 and r.status_code < 500:
                kept = {k: v for k, v in r.headers.items() if k in KEEP_HEADERS}
                sizes = [len(c) for c in chunks]
                reply = {"status": r.status_code, "headers": kept, "body": b"".join(chunks).decode(), "chunks": sizes}
                return {"id": f"{model}:{name}", "request": body, "reply": reply}
            time.sleep(min(float(r.headers.get("retry-after", 5)), 20))
    raise RuntimeError(f"{model}:{name} stayed rate-limited")


def lane(job: tuple[str, str, str], env: dict[str, str]) -> list[dict[str, Any]]:
    base, key_name, model = job
    out = []
    with httpx.Client(base_url=base, timeout=60) as client:
        for name in SHAPES:
            try:
                out.append(record(client, env[key_name], model, name))
            except (httpx.HTTPError, RuntimeError) as e:
                print("skipped", model, name, type(e).__name__, flush=True)
            time.sleep(1.0)
    return out


def main(env_file: Path) -> None:
    lines = env_file.read_text(encoding="utf-8").splitlines()
    env = {k: v.strip().strip("\"'") for k, v in (x.split("=", 1) for x in lines if "=" in x and x[0] != "#")}
    with ThreadPoolExecutor(len(MODELS)) as pool:
        rows = [r for part in pool.map(lambda m: lane(m, env), MODELS) for r in part]
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if any(env[k] in text for k in ("GROQ_API_KEY", "GEMINI_API_KEY")) or "org_" in text:
        raise SystemExit("a key or an account id is in the recordings: not saved")
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(
        len(rows),
        "recorded;",
        {s: sum(r["reply"]["status"] == s for r in rows) for s in {r["reply"]["status"] for r in rows}},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
