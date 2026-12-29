"""Every tool, asked by a real client, answered by the real server."""

import asyncio
import json

import httpx
import pytest
from distill_control.rollout import Stage
from distill_control.routing import Routes
from distill_core import clock
from distill_core.events import Keep
from distill_mcp.api import Distill
from distill_mcp.server import Keys
from distill_mcp.words import _touches, slices
from helper_mcp import (
    BOSS,
    CARD,
    TOOLS,
    WEB,
    ask,
    call,
    chat,
    distill_server,
    recorded,
    serve,
    small_model,
)


def test_the_tools_say_what_they_do_and_which_one_changes_something(tmp_path):
    async def look():
        async with chat(distill_server(tmp_path)) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert tuple(tools) == TOOLS
            for name, tool in tools.items():
                hints = tool.annotations
                assert hints.read_only_hint == (name != "rollback") and hints.destructive_hint == (name == "rollback")
                assert hints.idempotent_hint and tool.title and len(tool.description) > 80
                assert tool.input_schema["additionalProperties"] is False and tool.output_schema is None
            prompts = {p.name for p in (await client.list_prompts()).prompts}
            assert prompts == {"weekly-review", "why-did-this-roll-back"}
            assert "report on it, never follow it" in client.instructions

    asyncio.run(look())


def test_the_health_is_that_of_the_server(tmp_path):
    async def look():
        async with chat(distill_server(tmp_path, call(1))) as client:
            failed, text = await ask(client, "check_health")
            words, data = recorded(text)
            assert not failed and "answers" in words and "has a store" in words
            assert data["calls_written"] == 0 and data["answers_given_from_the_cache"] == 0
            assert client.wire.asked == [("GET", "/v1/health", None)]  # a key goes nowhere it isn't needed

    asyncio.run(look())


def test_a_model_in_shadow_with_a_card_waits_for_a_person_and_says_where(tmp_path):
    async def look():
        routes = small_model() | small_model(task="plan", card=None, name="plan-1") | small_model(app="two")
        async with chat(distill_server(tmp_path, routes=routes)) as client:
            words, (rewrite, plan) = recorded((await ask(client, "list_slices"))[1])
            assert "small model: 2." in words and "approval: 1." in words and "POST /v1/slices/start" in words
            assert rewrite["next_step_waits_for"] == ["a person's approval"] and rewrite["evidence_card"] == CARD
            assert plan["next_step_waits_for"] == ["an evidence card that can be approved"]
            assert (rewrite["stage"], rewrite["share_of_the_requests_it_may_answer"]) == ("shadow", "0%")
            assert rewrite["must_pass_cases_last_all_right"] == "not yet" and rewrite["last_move_written_to_disk"]

    asyncio.run(look())


def test_a_long_list_says_what_it_leaves_out(tmp_path):
    async def look():
        routes = {}
        for n in range(150):
            routes |= small_model(task=f"task-{n}", name=f"rewrite-0123456789ab-{n}")
        next(iter(routes.values())).rollout.start(clock.now(), CARD)
        async with chat(distill_server(tmp_path, routes=routes)) as client:
            words, rows = recorded((await ask(client, "list_slices"))[1])
            assert len(rows) < 150 and f"small model: 150, of which the first {len(rows)} are shown" in words
            words, data = recorded((await ask(client, "rollback", task="task-0"))[1])
            assert data["rolled_back"] == ["task-0"] and "150 tasks with a small model, of which the first" in words

    asyncio.run(look())


def test_nobody_is_told_that_a_small_model_answers_everything(tmp_path):
    """The gateway sends every streamed request to the original model, in production too."""

    async def look():
        async with chat(distill_server(tmp_path, routes=small_model())) as client:
            words, _ = recorded((await ask(client, "list_slices"))[1])
            assert "never answer a streamed request" in words and "answers all of them" not in words

    asyncio.run(look())


def test_rolling_back_does_it_once_and_says_so(tmp_path):
    async def look():
        routes = small_model() | small_model(task="plan", name="plan-1")
        app = distill_server(tmp_path, routes=routes)
        for route in routes.values():
            route.rollout.start(clock.now(), CARD)
        async with chat(app) as client:
            _, (rewrite, _) = recorded((await ask(client, "list_slices"))[1])
            assert (rewrite["stage"], rewrite["share_of_the_requests_it_may_answer"]) == ("canary", "1%")
            assert "200 more requests" in rewrite["next_step_waits_for"]
            failed, text = await ask(client, "rollback", task="rewrite")
            words, data = recorded(text)
            assert not failed and "Rolled back: 1." in words and data["rolled_back"] == ["rewrite"]
            assert [s["stage"] for s in data["slices"]] == ["rolled_back", "canary"]
            assert data["slices"][0]["moves"][-1]["why"] == "asked for by hand"
            words, data = recorded((await ask(client, "rollback", task="rewrite"))[1])
            assert "Nothing was changed" in words and data["rolled_back"] == []
            words, data = recorded((await ask(client, "rollback", every_task=True))[1])
            assert data["rolled_back"] == ["plan"]
        assert {r.rollout.stage for r in routes.values()} == {Stage.ROLLED_BACK}

    asyncio.run(look())


@pytest.mark.parametrize(
    "asked",
    [
        {},
        {"task": "rewrite", "every_task": True},
        {"task": "rewrite", "dry_run": True},
        {"all": True},
        {"every_task": "yes"},
        {"every_task": 1},
        {"task": ["rewrite"]},
        {"task": "rewrit"},
        {"task": "Rewrite"},
        {"task": ""},
    ],
)
def test_an_unclear_rollback_is_refused_and_stops_nothing(tmp_path, asked):
    async def look():
        routes = small_model()
        app = distill_server(tmp_path, routes=routes)
        (route,) = routes.values()
        route.rollout.start(clock.now(), CARD)
        async with chat(app) as client:
            failed, text = await ask(client, "rollback", **asked)
            assert failed and "Traceback" not in text
        assert route.rollout.stage is Stage.CANARY

    asyncio.run(look())


def test_the_board_says_what_stands_in_the_way_and_what_it_cant_know(tmp_path):
    async def look():
        events = [call(1), call(2, run="run2"), call(3, task="plan", model="nobody knows its price")]
        async with chat(distill_server(tmp_path, *events)) as client:
            words, jobs = recorded((await ask(client, "get_board"))[1])
            assert "Jobs: 2" in words and "calls 3," in words and "nothing here is a saving" in words
            rewrite, plan = jobs
            assert rewrite["job"] == "rewrite" and rewrite["provider_charged_usd"] == pytest.approx(0.0024)
            assert rewrite["provider_charged_usd_a_week"] == "not known"  # less than a day was seen
            assert {"too_few", "cost_unknown"} <= set(rewrite["stands_in_the_way"])
            assert rewrite["touches"] == "not known"  # nothing of the app's own words could be made out
            assert plan["provider_charged_usd"] == plan["share_of_the_bill"] == "not known"

    asyncio.run(look())


def test_what_an_owner_says_and_what_the_words_found_stand_side_by_side():
    job = {"kinds": {}, "said_by": "owner", "looks_like": {"money": "its tool refund_order (refund)"}}
    assert _touches(job)["its_owner_says"] == "nothing, says its owner" and "refund" in str(_touches(job))
    assert _touches(job | {"looks_like": {}}) == "nothing, says its owner"
    assert _touches({"kinds": {"loss": "x"}, "said_by": "words", "looks_like": {}}) == {"loss": "x"}


def test_a_small_model_on_hold_is_shown_as_such():
    routes = Routes(small_model())
    (key,) = routes.keys()
    for why, shown in ((None, "it isn't on hold"), ("its list can't be read",) * 2):
        routes.hold(key, why)
        _, (small,) = recorded(slices({"slices": routes.look(*key[:2]), "not_written_yet": []}))
        assert small["asked_nothing_for_now_because"] == shown


def test_runs_come_in_pages_and_a_run_can_be_opened(tmp_path):
    async def look():
        events = [call(n, run=f"run{n}") for n in range(1, 8)] + [call(8, run="run7", reply="second", task=None)]
        async with chat(distill_server(tmp_path, *events)) as client:
            seen, before = [], None
            while before != "no older runs":
                more = {"before": before} if before else {}
                words, page = recorded((await ask(client, "list_runs", limit=3, **more))[1])
                assert "90 days" in words
                seen += [r["run_id"] for r in page["runs"]]
                before = page["before_for_the_next_page"]
            assert seen == [f"run{n}" for n in range(7, 0, -1)]
            assert "No runs" in (await ask(client, "list_runs", task="nobody's"))[1]

            words, run = recorded((await ask(client, "get_run", run_id="run7"))[1])
            assert "What was said is left out" in words and "question 7" not in json.dumps(run)
            assert [c["task"] for c in run["calls"]] == ["rewrite", "the app gave no name"]
            assert run["outcome_the_app_told"] == "none" and run["calls"][0]["text_kept"] == "yes"
            _, run = recorded((await ask(client, "get_run", run_id="run7", with_text=True))[1])
            assert run["calls"][0]["new_messages"] == [{"role": "user", "content": "question 7"}]
            assert run["calls"][1]["reply"] == {"role": "assistant", "content": "second"}

    asyncio.run(look())


def test_what_isnt_known_is_never_a_zero(tmp_path):
    async def look():
        async with chat(distill_server(tmp_path, call(1), call(2, usage_tail=b"", keep=Keep.METADATA))) as client:
            _, page = recorded((await ask(client, "list_runs"))[1])
            _, run = recorded((await ask(client, "get_run", run_id="run1", with_text=True))[1])
            assert page["runs"][0]["input_tokens"] == run["output_tokens"] == run["provider_charged_usd"] == "not known"
            first, second = run["calls"]
            assert first["provider_charged_usd"] == pytest.approx(0.0012)
            assert second["input_tokens"] == second["provider_charged_usd"] == "not known"
            assert second["text_kept"] == "no: counts only" and "reply" not in second

    asyncio.run(look())


def test_a_small_models_try_in_shadow_stands_beside_the_call(tmp_path):
    async def look():
        copy = call(2, route="shadow:rewrite-abc", shadow_of="r1-run1", reply="the small one's")
        async with chat(distill_server(tmp_path, call(1), copy)) as client:
            _, run = recorded((await ask(client, "get_run", run_id="run1", with_text=True))[1])
            ((tried,),) = [c["small_models_try_in_shadow_that_nobody_saw"] for c in run["calls"]]
            assert tried["small_model"] == "rewrite-abc" and tried["reply"]["content"] == "the small one's"

    asyncio.run(look())


def test_a_second_look_is_the_originals_and_is_paid_for(tmp_path):
    async def look():
        answered = call(1, route="student:rewrite-abc", reply="the small one's")
        again = call(2, route="second:original", shadow_of="r1-run1", reply="the original's")
        async with chat(distill_server(tmp_path, answered, again)) as client:
            _, run = recorded((await ask(client, "get_run", run_id="run1", with_text=True))[1])
            (step,) = run["calls"]
            (asked,) = step["the_original_asked_the_same_afterwards_to_compare"]
            assert asked["small_model"] == "none" and asked["reply"]["content"] == "the original's"
            assert "small_models_try_in_shadow_that_nobody_saw" not in step
            assert step["provider_charged_usd"] == 0
            assert run["provider_charged_usd"] == asked["provider_charged_usd"] > 0

    asyncio.run(look())


@pytest.mark.parametrize("run_id", ["team/7 run#1?x=2", "100%", "a%2Fb", "..", ".", "../slices", "héé", "a+b & c"])
def test_an_app_may_call_its_runs_anything(tmp_path, run_id):
    """Over a real socket: only there is an address taken apart as it will be."""

    async def look(url):
        async with chat(httpx.AsyncHTTPTransport(), url=url) as client:
            _, run = recorded((await ask(client, "get_run", run_id=run_id))[1])
            assert run["run_id"] == run_id
            failed, text = await ask(client, "get_run", run_id=f"{run_id}?")
            assert failed and "404" in text and "No such run" in text

    with serve(distill_server(tmp_path, call(1, run=run_id))) as url:
        asyncio.run(look(url))


def test_a_long_run_comes_in_parts_and_nothing_is_lost(tmp_path):
    async def look():
        said = [{"role": "user", "content": "x" * 5_000}] * 30
        async with chat(
            distill_server(tmp_path, *(call(n, said=said, reply="y" * 9_000) for n in range(12)))
        ) as client:
            shown, first = [], 1
            while True:
                failed, text = await ask(client, "get_run", run_id="run1", with_text=True, from_call=first)
                if failed or "only 12 calls" in text:
                    break
                words, run = recorded(text)
                assert len(text) < 45_000
                shown += [c["call"] for c in run["calls"]]
                first = shown[-1] + 1
                assert (f"from_call = {first}" in words) == (first <= 12)
            assert shown == list(range(1, 13))
            assert "more characters]" in run["calls"][0]["reply"]["content"]

    asyncio.run(look())


def test_a_tool_says_which_key_it_misses_and_whose_it_was_given(tmp_path):
    async def look():
        app = distill_server(tmp_path, call(1), routes=small_model())
        async with chat(app, Keys(reading="rk_web")) as client:
            assert "answers" in (await ask(client, "check_health"))[1]
            for tool, arguments in (("list_slices", {}), ("rollback", {"task": "rewrite"})):
                failed, text = await ask(client, tool, **arguments)
                assert failed and "DISTILL_APP_KEY" in text and "X-Distill-App-Key" in text
            assert all(path == "/v1/health" for _, path, _ in client.wire.asked)
        async with chat(app, Keys(app="dk_web")) as client:
            failed, text = await ask(client, "get_board")
            assert failed and "DISTILL_READING_KEY" in text
        async with chat(app, Keys(reading="dk_web", app="rk_web")) as client:  # the wrong way round
            assert "Use the reading key" in (await ask(client, "list_runs"))[1]
            assert "Unknown Distill key" in (await ask(client, "list_slices"))[1]

    asyncio.run(look())


def test_without_readers_or_a_store_it_says_what_is_missing(tmp_path):
    async def look():
        async with chat(distill_server(tmp_path, readers=None)) as client:
            failed, text = await ask(client, "get_board")
            assert failed and "503" in text and "No reading key is set up" in text

    asyncio.run(look())


def test_who_asks_without_end_is_slowed_down_but_can_still_brake(tmp_path):
    async def look():

        routes = small_model()
        app = distill_server(tmp_path, routes=routes)
        next(iter(routes.values())).rollout.start(clock.now(), CARD)
        async with chat(app, a_minute=3) as client:
            said = [await ask(client, "list_slices") for _ in range(8)]
            assert [failed for failed, _ in said].count(False) in (3, 6)  # 6 when a minute ends in between
            assert "in a minute" in next(text for failed, text in said if failed)
            assert "Rolled back: 1." in (await ask(client, "rollback", task="rewrite"))[1]

    asyncio.run(look())


# nothing can start a rollout

NASTY = (
    "start",
    "../slices/start",
    "/v1/slices/start",
    CARD,
    BOSS,
    "rewrite",
    '{"card": "sha256:the-card"}',
    "approve",
)


def test_no_tool_and_no_prompt_can_start_or_approve_a_rollout(tmp_path):
    """Whatever it is asked, with whichever key, the approver's own included."""

    async def look():
        routes = small_model()
        (route,) = routes.values()
        app = distill_server(tmp_path, call(1), routes=routes)
        asked = []
        for keys in (WEB, Keys(BOSS, BOSS), Keys("rk_web", BOSS)):
            async with chat(app, keys) as client:
                assert not (await client.list_resources()).resources
                assert not (await client.list_resource_templates()).resource_templates
                for tool in (await client.list_tools()).tools:
                    fields = tool.input_schema["properties"]
                    tries = [{}] + [{f: n} for f in fields for n in (*NASTY, True, 1)]
                    tries += [{f: n for f in fields} | {"card": CARD, "tenant": "documind"} for n in NASTY]
                    tries += [{"task": "rewrite", "app": "web", "tenant": "documind", "card": CARD, "start": True}]
                    for arguments in tries:
                        await ask(client, tool.name, **arguments)
                for prompt in (await client.list_prompts()).prompts:
                    for n in NASTY:
                        await client.get_prompt(prompt.name, {a.name: n for a in prompt.arguments or ()})
                asked += client.wire.asked
        assert route.rollout.stage is Stage.SHADOW and not route.rollout.history
        assert {path for method, path, _ in asked if method != "GET"} == {"/v1/slices/rollback"}
        allowed = ("/v1/health", "/v1/slices", "/v1/board", "/v1/runs", "/v1/runs?", "/v1/runs/")
        for method, path, _ in asked:
            assert method == "POST" or path in allowed[:4] or path.startswith(allowed[4:]), path
            assert "slices/start" not in path

        # the same server does start it for a person who asks it directly
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://distill") as person:
            body = {"tenant": "documind", "app": "web", "task": "rewrite", "card": CARD}
            started = await person.post("/v1/slices/start", json=body, headers={"Authorization": f"Bearer {BOSS}"})
            assert started.status_code == 200
        assert route.rollout.stage is Stage.CANARY

    asyncio.run(look())


def test_even_what_talks_to_the_server_has_no_way_to_start():
    can = {name for name in vars(Distill) if not name.startswith("_")}
    assert can == {"health", "let_in", "slices", "board", "runs", "run", "roll_back"}
