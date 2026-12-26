import json
import re
from datetime import date
from pathlib import Path

import httpx
import pytest
from distill_core.events import Keep
from distill_core.store import Scrubbed, TraceStore
from distill_evals.contamination import Guard, Registered
from distill_evals.datasets import build
from distill_evals.teachers import POLICIES, Refused, Signed, Teachers, load, plain, providers_at
from distill_gateway.app import create_app
from distill_gateway.config import UPSTREAMS, App, Settings, key_digest
from fastapi.testclient import TestClient

TABLE = Path(__file__).resolve().parents[3] / "config" / "teachers.json"
TERMS = load(TABLE)
NOTE = {
    "tenant": "acme",
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    "legal_basis": "Anthropic's written permission of 1 December 2026",
    "signed_by": "A. Person, head of legal",
    "signed_at": "2026-12-26",
}


def note(folder, **changes):
    path = folder / "signed.json"
    path.write_text(json.dumps({k: v for k, v in (NOTE | changes).items() if v is not None}), encoding="utf-8")
    return Signed.load(path)


def at(provider, *signed, tenant="acme", **really):
    return Teachers(TERMS, tenant, provider, really, signed)


def asked(*models, **more):
    return [{"model": m} | more for m in models]


def test_every_row_says_what_was_read_where_and_when():
    for t in TERMS:
        assert t.policy in POLICIES and t.models and t.provider and t.licence and t.says and t.quote
        assert t.source.startswith("https://") and date.fromisoformat(t.seen) <= date.today()
        assert all(m == plain(m) for m in t.models), "a pattern that no name can match"
        assert t.policy != "yes" or "*" not in t.models, "a yes is for models somebody has looked at"


def test_no_model_is_in_the_table_twice():
    for t in TERMS:
        for m in t.models:
            assert sum(other.cover(t.provider, m.replace("*", "x")) for other in TERMS) == 1, (t.provider, m)


@pytest.mark.parametrize(
    "model",
    [
        "ggml-org/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf",
        "gpt-oss-20b-Q8_0.gguf",
        "openai/gpt-oss-120b",
        "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        "Qwen/Qwen3-0.6B-GGUF",
        "Qwen/Qwen3.5-9B",
        "none/scripted",
        "deepseek-ai/DeepSeek-R1",
    ],
)
def test_the_open_models_we_run_ourselves_may_teach(model):
    (used,) = at("self-hosted").check(asked(*[model] * 3))
    assert (used["model"], used["policy"], used["calls"]) == (model, "yes", 3) and used["source"] and used["seen"]


@pytest.mark.parametrize(
    ("provider", "model", "why"),
    [
        ("anthropic", "claude-sonnet-5", "permission first"),
        ("openai", "gpt-5", "compete with OpenAI"),
        ("gemini-api-free", "gemini-3.5-flash-lite", "competing models"),
        ("gemini-api-paid", "gemini-3.5-flash-lite", "competing models"),
        ("self-hosted", "meta-llama/Meta-Llama-3-8B-Instruct", "forbids improving"),
        ("self-hosted", "meta-llama/Llama-3.3-70B-Instruct", 'begins with "Llama"'),
        ("groq", "openai/gpt-oss-20b", "Somebody has to vouch"),
        ("openrouter", "google/gemma-4-31b-it:free", "middleman"),
    ],
)
def test_a_blocked_teacher_is_refused_with_its_name_and_the_reason(provider, model, why):
    with pytest.raises(Refused, match=why) as e:
        at(provider).check(asked(model))
    assert model in str(e.value) and provider in str(e.value) and "https://" in str(e.value)


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("self-hosted", "claude-sonnet-5"),  # nobody hosts that themselves
        ("self-hosted", "Qwen/Qwen2.5-3B-Instruct"),
        ("self-hosted", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"),
        ("self-hosted", "gpt-oss-20b-uncensored"),
        ("groq", "moonshotai/kimi-k3"),
        ("mistral", "a-new-family"),
        ("somewhere", "gpt-oss-20b"),
        ("self-hosted", None),
        ("self-hosted", ""),
    ],
)
def test_an_unknown_teacher_is_never_a_yes(provider, model):
    with pytest.raises(Refused, match="not in the table"):
        at(provider).check(asked(model))


def test_one_bad_row_among_thousands_is_enough():
    with pytest.raises(Refused, match=r"gemini-3.5-flash \(self-hosted\) answered 1 of 5000 calls"):
        at("self-hosted").check(asked(*["openai/gpt-oss-20b"] * 4999, "gemini-3.5-flash"))


@pytest.mark.parametrize(
    ("provider", "allowed", "other", "really"),
    [
        ("self-hosted", "openai/gpt-oss-20b", "anthropic/claude-sonnet-5", {}),
        ("self-hosted", "openai/gpt-oss-20b", "a-fallback", {"a-fallback": "claude-sonnet-5"}),
        ("mistral", "mistral-small-2506", "open-mixtral-8x22b", {}),
    ],
)
def test_every_model_of_a_run_is_judged_by_itself(provider, allowed, other, really):
    """The names were once joined into one, and of that only the end counted."""
    teachers = at(provider, **really)
    assert teachers.check([{"model": (allowed, allowed)}])[0]["calls"] == 1
    for both in ((allowed, other), (other, allowed)):
        with pytest.raises(Refused, match=re.escape(really.get(other, other))):
            teachers.check([{"model": both}])


@pytest.mark.parametrize(
    ("host", "said", "fine"),
    [
        ("api.groq.com", "groq", True),
        ("api.groq.com", "self-hosted", False),  # the same weights under other terms
        ("eu.api.openai.com", "self-hosted", False),
        ("generativelanguage.googleapis.com", "gemini-api-paid", True),
        ("api.groq.com.our-proxy.example", "self-hosted", True),  # an address we don't know: their word counts
        ("notopenrouter.ai", "self-hosted", True),
        (None, "self-hosted", True),  # an imported call
    ],
)
def test_an_address_we_know_overrules_what_is_said(host, said, fine):
    assert (said in providers_at(host or "", said)) is fine
    if not fine:
        rows = asked("gpt-oss-20b", host="our-own-machine") + asked("gpt-oss-20b", host=host)
        with pytest.raises(Refused, match=f"1 of 2 calls went to {host}, and that isn't {said}"):
            at(said).check(rows)


def test_a_stand_in_is_judged_and_reported_under_its_own_name():
    (used,) = at("self-hosted", rehearsal="Qwen3-0.6B-Q8_0.gguf").check(asked("rehearsal", "rehearsal"))
    assert used["model"] == "Qwen3-0.6B-Q8_0.gguf"
    with pytest.raises(Refused, match="claude-sonnet-5"):
        at("self-hosted", rehearsal="claude-sonnet-5").check(asked("rehearsal"))


def test_a_signed_file_lets_its_own_tenant_use_its_own_teacher(tmp_path):
    (used,) = at("anthropic", note(tmp_path)).check(asked("claude-sonnet-5"))
    assert used["policy"] == "no" and used["signed"] == NOTE


@pytest.mark.parametrize(
    "changes",
    [
        {"tenant": "other"},
        {"provider": "google-cloud"},
        {"model": "claude-haiku-5"},
        {"model": "claude-*"},
        {"model": "*"},
    ],
)
def test_a_signed_file_is_for_nobody_and_nothing_else(tmp_path, changes):
    with pytest.raises(Refused, match="acme has not signed for it"):
        at("anthropic", note(tmp_path, **changes)).check(asked("claude-sonnet-5"))


def test_a_signature_does_not_replace_reading_the_terms(tmp_path):
    with pytest.raises(Refused, match="not in the table"):
        at("somewhere", note(tmp_path, provider="somewhere", model="new-model")).check(asked("new-model"))


@pytest.mark.parametrize("missing", list(NOTE))
@pytest.mark.parametrize("value", [None, "", "  ", 7])
def test_an_incomplete_signed_file_is_refused(tmp_path, missing, value):
    with pytest.raises(Refused, match="not complete"):
        note(tmp_path, **{missing: value})


def test_a_signed_file_with_no_date_or_with_a_limit_we_cannot_keep_is_refused(tmp_path):
    with pytest.raises(Refused, match="not a date"):
        note(tmp_path, signed_at="last week")
    with pytest.raises(Refused, match="valid_until"):
        note(tmp_path, valid_until="2027-01-31")
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    with pytest.raises(Refused, match="not complete"):
        Signed.load(tmp_path / "list.json")


def test_a_policy_nobody_knows_is_an_error(tmp_path):
    row = json.loads(TABLE.read_text(encoding="utf-8"))["teachers"][0]
    (tmp_path / "t.json").write_text(json.dumps({"teachers": [row | {"policy": "probably"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="probably"):
        load(tmp_path / "t.json")


# from the call to the set

GUARD = Guard([Registered.of("exam", "made up", ["How many bridges does the frozen exam say were painted?"])])
OWN = "http://our-own-machine/v1"


def as_it_is(_, request, reply):
    return tuple(Scrubbed(x.decode(), x.decode(), ()) for x in (request, reply))


async def provider(request):
    async def body():
        choice = {"message": {"role": "assistant", "content": "Yes."}, "finish_reason": "stop"}
        yield json.dumps({"model": "gpt-oss-20b", "choices": [choice]}).encode()

    return httpx.Response(200, headers={"content-type": "application/json"}, content=body())


def test_answers_of_two_providers_are_not_taken_for_those_of_one():
    """One tenant, two apps: one asks our own machine, the other asks Groq, whose terms need a signature."""
    apps = {
        key_digest(key): App("acme", key, url, "k", Keep.CONTENT, explicit_content=False)
        for key, url in (("own", OWN), ("groq", UPSTREAMS["groq"]))
    }
    store = TraceStore(":memory:", as_it_is)
    http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    api = create_app(Settings(apps, b"k" * 32), store, http, forget=store.delete)
    with TestClient(api) as client:
        for n, key in enumerate(("own", "groq") * 5):
            asked = {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": f"Is number {n} free?"}]}
            headers = {"Authorization": f"Bearer {key}", "X-Distill-User": f"u{n}"}
            assert client.post("/v1/chat/completions", json=asked, headers=headers).status_code == 200
    rows, own = store.training_rows("acme"), store.training_rows("acme", app="own")
    store.close()
    assert len(rows) == 10 and len(own) == 5
    with pytest.raises(Refused, match=r"5 of 10 calls went to api\.groq\.com"):
        build(rows, GUARD, Teachers(TERMS, "acme", "self-hosted"))
    assert build(own, GUARD, Teachers(TERMS, "acme", "self-hosted")).report["asked_at"] == {"our-own-machine": 5}
