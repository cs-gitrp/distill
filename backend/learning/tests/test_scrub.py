import itertools
import json
import random
import re
import time

import pytest
from distill_core.events import CaptureEvent, Keep
from distill_core.store import TraceStore
from distill_learning.names import (
    NameFinder,
    asked_again,
    introduced,
    is_description,
    is_nobody,
    windows,
    with_first_name,
)
from distill_learning.pii_rules import find, iban_check
from distill_learning.scrub import Scrubber
from distill_learning.stand_ins import StandIns, plain
from distill_learning.word_lists import LESS_COMMON, NO_NAME, NOBODY, RARELY

PEOPLE = ["Asha Kulkarni", "Rohan", "आशा कुलकर्णी", "priya das"]
KEY = b"k" * 32


def names(text):
    return [m.span() for p in PEOPLE for m in re.finditer(re.escape(p), text)]


def request(*messages, **more):
    return json.dumps({"model": "m", "messages": list(messages), **more}).encode()


def user(content):
    return {"role": "user", "content": content}


def reply(content="ok", **more):
    return json.dumps({"choices": [{"message": {"content": content, **more}, "finish_reason": "stop"}]}).encode()


def stream(*deltas, finish="stop"):
    chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def run(req, rep=None, run_id="run1", key=KEY):
    out = Scrubber(names, key)(run_id, req, rep or reply())
    assert out is not None
    return out


def everything(out):
    return "".join(s.display + s.train for s in out)


def content(side):
    return json.loads(side.train)["messages"][-1]["content"]


def test_details_become_tags_for_people_and_stand_ins_for_training():
    asked, answered = run(request(user("I'm Asha Kulkarni, call 98765 43210")), reply("Noted, Asha Kulkarni."))
    shown = json.loads(asked.display)["messages"][0]["content"]
    assert re.fullmatch(r"I'm <PERSON_\w{4}>, call <PHONE_\w{4}>", shown)
    assert asked.tags == ("PERSON", "PHONE")
    stand_in = re.fullmatch(r"I'm (\w+ \w+), call 1\d{4} \d{5}", content(asked))[1]
    assert json.loads(answered.train)["choices"][0]["message"]["content"] == f"Noted, {stand_in}."


def test_one_person_keeps_one_stand_in_within_a_run_only():
    body = request(user("Asha Kulkarni called. asha@example.org"))
    assert run(body)[0] == run(body)[0]
    assert run(body)[0].train != run(body, run_id="run2")[0].train
    assert run(body)[0].train != run(body, key=b"other" * 8)[0].train


def test_a_name_found_once_is_hidden_everywhere():
    out = run(request(user("Asha Kulkarni wrote to us.")), reply("Kulkarni asked for a refund; Asha is waiting."))
    assert "Asha" not in everything(out) and "Kulkarni" not in everything(out)


def test_a_detail_split_across_stream_pieces_is_seen_whole():
    out = run(
        request(user("hi")),
        stream({"role": "assistant", "content": "Call 98765"}, {"content": " 432"}, {"content": "10"}),
    )
    assert "PHONE" in out[1].tags and "43210" not in everything(out)


def test_tool_calls_are_read_as_data():
    inner = {"id": "9876543210", "type": "Rohan", "to": {"name": "Zed Q", "pan": "ABCPD1234E"}, "n": 9876543210}
    call = {"id": "c1", "type": "function", "function": {"name": "send_sms", "arguments": json.dumps(inner)}}
    result = {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"note": "आशा कुलकर्णी"})}  # \\u escapes
    first = {"index": 0, "id": "c2", "function": {"name": "send_sms", "arguments": '{"to": "Ro'}}
    second = {"index": 0, "function": {"arguments": 'han"}'}}
    out = run(
        request(user("go"), {"role": "assistant", "tool_calls": [call]}, result),
        stream({"tool_calls": [first]}, {"tool_calls": [second]}, finish="tool_calls"),
    )
    text = everything(out)
    for original in ("9876543210", "Rohan", "Zed", "ABCPD1234E", "आशा", "\\u0906"):
        assert original not in text
    kept = json.loads(out[0].train)["messages"]
    assert kept[1]["tool_calls"][0]["function"]["name"] == "send_sms" and kept[2]["tool_call_id"] == "c1"
    assert isinstance(json.loads(kept[1]["tool_calls"][0]["function"]["arguments"])["n"], int)
    assert json.loads(out[1].train)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "send_sms"


def test_secrets_pictures_and_unknown_fields_are_dropped():
    parts = [
        {"type": "text", "text": "password: hunter2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    out = run(request(user(parts), user="asha@example.org", metadata={"who": "Asha"}, brand_new="Asha"))
    text = everything(out)
    assert not any(x in text for x in ("hunter2", "AAAA", "example.org", "Asha", "metadata", "brand_new"))
    assert "[removed]" in out[0].train


def knows(*people):
    def finder(text):
        return [m.span() for p in people for m in re.finditer(re.escape(p), text)]

    return finder


def said(text, *people, answer="ok"):
    """The training copy of one message, with a name finder that knows only these people, written exactly so."""
    out = Scrubber(knows(*people), KEY)("run1", request(user(text)), reply(answer))
    assert out is not None
    return content(out[0]), json.loads(out[1].train)["choices"][0]["message"]["content"], out[0]


NUMBERS = {
    "PHONE": "+1 (415) 555-2671", "SSN": "123-45-6789", "IBAN": "GB29 NWBK 6016 1331 9268 19",
    "VOTER_ID": "ABC1234567", "DRIVING_LICENCE": "MH12 20110012345", "BANK_ACCOUNT": "50100234567891",
    "PASSPORT": "K1234567",
}  # fmt: skip
SAID = "Phone {PHONE}, SSN {SSN}, IBAN {IBAN}, voter id {VOTER_ID}, driving licence {DRIVING_LICENCE}, "
SAID += "account number {BANK_ACCOUNT}, Passport No: {PASSPORT}."


def test_every_kind_of_number_is_removed_wherever_it_is_said():
    fields = {
        "phone": NUMBERS["PHONE"], "ssn": 123456789, "iban": NUMBERS["IBAN"], "voterId": NUMBERS["VOTER_ID"],
        "driving-licence": NUMBERS["DRIVING_LICENCE"], "account_number": 50100234567891,
        "Passport": {"number": NUMBERS["PASSPORT"]},
    }  # fmt: skip
    call = {"id": "c1", "type": "function", "function": {"name": "save", "arguments": json.dumps(fields)}}
    result = {
        "role": "tool",
        "tool_call_id": "c1",
        "content": json.dumps({"saved": [fields], "note": SAID.format(**NUMBERS)}),
    }
    out = run(request(user("go"), {"role": "assistant", "tool_calls": [call]}, result), reply(SAID.format(**NUMBERS)))
    assert out[0].tags == out[1].tags == tuple(sorted(NUMBERS))
    for copy in (out[0].display, out[0].train, out[1].display, out[1].train):
        assert not [k for k, v in NUMBERS.items() if plain(v) in plain(copy)]
    kept = json.loads(json.loads(out[0].train)["messages"][2]["content"])
    assert isinstance(kept["saved"][0]["account_number"], int)


def test_a_number_known_from_its_field_is_hidden_where_nothing_says_what_it_is():
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "pay", "arguments": '{"account_number": "50100234567891"}'},
    }
    asked = request(user("Pay 5010-0234-5678-91 please"), {"role": "assistant", "tool_calls": [call]})
    out = run(asked, reply("Paid to 50100234567891."))
    assert out[0].tags == out[1].tags == ("BANK_ACCOUNT",)
    account = json.loads(json.loads(out[0].train)["messages"][1]["tool_calls"][0]["function"]["arguments"])
    assert json.loads(out[1].train)["choices"][0]["message"]["content"] == f"Paid to {account['account_number']}."


@pytest.mark.parametrize(
    ("field", "secret"),
    [
        ("password", "hunter2secret"), ("Password", "sunshine"), ("user-password", "x y z w"), ("userPassword", "abcd"),
        ("otp", "482913"), ("OTP_code", 482913), ("pin", 4821), ("cvv", 123), ("CVV2", "123"), ("secret", "x9Y8z7"),
        ("api_key", "Zx81mmQpLr"), ("X-API-Key", "Zx81mmQpLr"), ("apiKey", "Zx81mmQpLr"), ("token", "Zx81mmQpLr"),
        ("client_secret", "Zx81mmQpLr"),
        ("access-token", "Zx81mmQpLr"), ("Authorization", "Basic Zx81mmQpLr"), ("passwd", "abcd"), ("pwd", "abcd"),
        ("verification_code", "482913"), ("secret", '{"a": "Zx81mmQpLr"}'),
        ("password_confirmation", "sunshine"), ("passwordConfirm", "sunshine"), ("password2", "sunshine"),
        ("passwords", "sunshine"), ("pass", "sunshine"), ("pw", "sunshine"), ("creds", "sunshine"), ("otps", "482913"),
        ("backup_codes", "8f3k-9qlm"), ("recovery_code", "8f3k"), ("api_keys", "Zx81mm"), ("openai_key", "Zx81mm"),
        ("stripe-key", "Zx81mm"), ("ssh_key", "Zx81mm"), ("tokens", "Zx81mm"), ("bearer", "Zx81mm"),
        ("basic_auth", "Zx81mm"), ("session_id", "Zx81mm"), ("cookies", "Zx81mm"),
        ("seed_phrase", "sunshine mango"), ("mnemonic", "sunshine mango"), ("security_answer", "sunshine"),
        ("verify_code", "Zx81mm"), ("authorizationCode", "Zx81mm"), ("pinNo", 4821), ("wifiPass", "sunshine"),
    ],
)  # fmt: skip
def test_a_secret_is_known_by_its_field_alone(field, secret):
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "login", "arguments": json.dumps({"user": "x", field: secret})},
    }
    result = {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"tried": [{field: secret}]})}
    out = run(request(user("go"), {"role": "assistant", "tool_calls": [call]}, result), reply())
    asked, answered = json.loads(out[0].train)["messages"][1:]
    assert json.loads(asked["tool_calls"][0]["function"]["arguments"]) == {"user": "x", field: "[removed]"}
    assert json.loads(answered["content"]) == {"tried": [{field: "[removed]"}]}


def test_a_secret_is_known_by_the_label_or_the_field_around_it():
    inner = {"fields": [{"name": "password", "value": "hunter2secret"}], "otp": {"value": 482913}}
    inner["github_token"] = {"raw": "Zx81mm"}
    out = run(request({"role": "tool", "tool_call_id": "c", "content": json.dumps(inner)}), reply("It took 482913."))
    assert not [x for x in ("hunter2secret", "482913", "Zx81mm") if x in everything(out)]
    assert json.loads(content(out[0]))["fields"] == [{"name": "password", "value": "[removed]"}]


def tool(inner, *people):
    """The training copy of a tool result."""
    text = inner if isinstance(inner, str) else json.dumps(inner)
    out = Scrubber(knows(*people), KEY)("r", request({"role": "tool", "tool_call_id": "c", "content": text}), reply())
    assert out is not None
    return json.loads(content(out[0]))


@pytest.mark.parametrize(
    "beside",
    [
        {"type": "password"}, {"id": "password"}, {"param": "password"}, {"selector": "input[name='password']"},
        {"element": "Password textbox", "ref": "e12"}, {"name": "login", "type": "password"}, {"title": "Password"},
        {"question": "Password?"},
    ],
)  # fmt: skip
@pytest.mark.parametrize("key", ["value", "text", "input", "content"])
def test_a_secret_typed_into_a_form_is_known_by_whatever_names_the_box(beside, key):
    assert tool({**beside, key: "sunshine"})[key] == "[removed]"


@pytest.mark.parametrize(
    ("kind", "number"), [("aadhaar", "123456789012"), ("Passport", "K1234567"), ("voter_id", "ABC1234567")]
)
@pytest.mark.parametrize(
    ("label", "key"),
    [("documentType", "documentNumber"), ("id_type", "id_number"), ("type", "value"), ("proof_type", "id")],
)
def test_the_kind_of_document_says_what_the_number_beside_it_is(kind, number, label, key):
    kept = tool({label: kind, key: number})
    assert kept[label] == kind and kept[key] != number


def test_a_table_of_rows_is_read_under_the_names_of_its_columns():
    first_row = {
        "rows": [["name", "passport", "password"], ["Zed", "K1234567", "sunshine"], ["Q", "K7654321", "moonlight"]]
    }
    beside = {"columns": ["phone", {"name": "otp", "type": "text"}], "rows": [["4155552671", "482913"]]}
    pairs = {"headers": [["Accept", "text/html"], ["Cookie", "sid=1"]]}
    text = json.dumps([tool(first_row), tool(beside), tool(pairs)])
    for original in ("Zed", "K1234567", "K7654321", "sunshine", "moonlight", "4155552671", "482913", "sid=1"):
        assert original not in text
    assert tool(first_row)["rows"][0] == first_row["rows"][0] and "text/html" in text


def test_everything_inside_a_field_that_says_what_it_holds_is_taken_for_that():
    kept = tool(
        {"address": {"line1": "Rose Villa", "pin": 411001}, "name": {"first": "Zed"}, "credentials": {"user": "zq"}}
    )
    assert kept["address"] == {"line1": "[address]", "pin": "[removed]"}
    assert kept["name"]["first"] != "Zed" and kept["credentials"] == {"user": "[removed]"}


@pytest.mark.parametrize(
    "field", ["billing_address", "shippingAddress", "permanent-address", "addressLine1", "address_2", "Address"]
)
def test_a_home_address_is_known_by_any_field_that_says_address(field):
    assert tool({field: "12 MG Road, Pune 411001"}) == {field: "[address]"}


def test_an_address_that_is_not_a_home_stays_what_it_is():
    inner = {"ip_address": "10.0.0.12", "server_address": "db.internal:5432", "mac_address": "00:1a:2b:3c:4d:5e"}
    assert tool(inner) == inner
    assert tool({"address": "asha@example.org"})["address"].endswith("@example.com")


def test_a_town_in_an_address_is_not_hidden_in_every_sentence():
    kept = tool({"address": {"line1": "12 MG Road", "city": "New Delhi"}, "note": "12 MG Road is our New Delhi office"})
    assert kept["note"] == "[address] is our New Delhi office"


def test_a_birthday_and_json_after_an_empty_line_are_read_too():
    assert tool('\n {"birthday": "1990-03-12", "address": "12 MG Road"}') == {
        "birthday": "[date of birth]", "address": "[address]",
    }  # fmt: skip


def test_a_description_of_a_password_field_is_not_a_password():
    schema = {"properties": {"password": {"type": "string", "description": "At least 8 characters"}}}
    schema["properties"]["pin"] = {"type": ["string", "null"], "description": "Four digits"}
    assert tool(schema) == schema


def test_a_description_that_also_holds_the_password_loses_only_the_password():
    field = {"password": {"type": "string", "value": "sunshine"}}
    assert tool(field) == {"password": {"type": "string", "value": "[removed]"}}


def test_a_page_with_the_title_password_keeps_its_text():
    page = {"title": "Password", "content": "To choose a new one, open Settings and follow the link we email. " * 2}
    assert tool(page) == page


@pytest.mark.parametrize(
    "inner",
    [
        {"cell": "4155552671"}, {"phone": {"countryCode": "+1", "nationalNumber": "4155552671"}},
        {"phones": {"home": "4155552671"}}, {"mobile": {"primary": 4155552671}}, {"wa_id": "4155552671"},
    ],
)  # fmt: skip
def test_a_phone_number_is_known_however_deep_it_lies_in_the_field(inner):
    assert "4155552671" not in json.dumps(tool(inner))


@pytest.mark.parametrize("field", ["contact_name", "employeeName", "nominee", "recipient-name", "driver_name"])
def test_a_name_is_known_by_the_part_somebody_plays(field):
    assert tool({field: "Zed Quax"})[field] != "Zed Quax"


def test_a_field_name_in_capitals_is_split_into_words():
    kept = tool({"ACNumber": "50100234567891", "PANNumber": "ABCPD1234E", "phone1": "4155552671"})
    assert not {"50100234567891", "ABCPD1234E", "4155552671"} & set(kept.values())


@pytest.mark.parametrize(
    ("password", "answer", "hidden"),
    [
        ("QwertyZxcvb", "I logged in with QwertyZxcvb.", True),
        ("sunshine", "Your password sunshine is weak.", True),
        ("mango", "Your password is mango, and 'mango' is weak.", True),
        ("mango", "A mango a day.", False),
        ("Ahmed", "I tried “Ahmed” first.", True),
    ],
)
def test_a_password_of_letters_is_hidden_again_where_it_cannot_be_mistaken(password, answer, hidden):
    assert (password not in said(f"password: {password}", answer=answer)[1]) == hidden


def test_a_word_about_a_password_is_not_hidden_everywhere():
    out = run(request({"role": "tool", "content": '{"auth": "required"}'}), reply("A login is required here."))
    assert "A login is required here." in out[1].train


def test_a_code_found_once_is_hidden_again_but_not_a_number_that_only_looks_like_a_short_one():
    text, answer, _ = said("OTP 482913, ATM PIN 4821", answer="482 913 worked, 4821 too. See pages 48, 21 and 48-21.")
    assert text == "OTP [removed], ATM PIN [removed]"
    assert answer == "[removed] worked, [removed] too. See pages 48, 21 and 48-21."


def test_a_hidden_password_does_not_make_the_record_unusable():
    assert "****" not in everything(run(request({"role": "tool", "content": '{"password": "**********"}'})))


def test_fields_that_only_sound_secret_are_kept():
    inner = {"max_tokens": 200000, "next_page_token": "abc123def456", "sort_key": "a1b2c3d4", "pin_code": "411001"}
    inner |= {"order_id": "9876543210", "invoice_number": 9876543210, "amount": 7500000000, "at_ms": 1735123456789}
    out = run(request({"role": "tool", "tool_call_id": "c", "content": json.dumps(inner)}))
    assert json.loads(content(out[0])) == inner and out[0].tags == ()


def test_numbers_written_as_numbers_are_read_too():
    inner = {"dob": 19900312, "phone": 9876543210.0, "n": 9876543210.0, "ssn": 123456789, "share": 0.25, "ok": True}
    out = run(request({"role": "tool", "tool_call_id": "c", "content": json.dumps(inner)}))
    kept = json.loads(content(out[0]))
    assert kept["dob"] == "[date of birth]" and kept["share"] == 0.25 and kept["ok"] is True
    assert not [x for x in ("19900312", "9876543210", "123456789") if x in everything(out)]


@pytest.mark.parametrize(
    "written", ["ROHAN SHARMA", "rohan sharma", "Rohan  Sharma", "rohan_sharma", "SHARMA", "Sharma", "rohan"]
)
def test_a_name_found_once_is_hidden_in_any_capitals(written):
    text, answer, _ = said(f"Rohan Sharma called. Then {written} signed.", "Rohan Sharma", answer=f"{written} it is")
    assert not re.search("rohan|sharma", text + answer, re.I)


def test_ordinary_words_that_match_a_name_stay():
    kept = [
        "Will you mark the page where it rose?",
        "Mark the date. The rose is red.",
        "LAST WILL AND TESTAMENT",
        "It will leave a mark.",
        "- Will the tenant pay in May 2024?",
    ]
    text, _, _ = said("Mark Rose met Will May.\n" + "\n".join(kept), "Mark Rose", "Will May")
    assert text.splitlines()[1:] == kept


def test_a_name_that_is_also_a_word_is_hidden_in_small_letters_unless_it_is_clearly_the_word():
    here = "is mark here? i can ask mark. mark the date, and i will. what does it say about will"
    text, _, _ = said(f"Mark Rose met Will May.\n{here}", "Mark Rose", "Will May")
    assert re.fullmatch(
        r"is (\w+) here\? i can ask \1\. mark the date, and i will\. what does it say about (?!will)\w+",
        text.splitlines()[1],
    )


def test_a_word_that_few_are_called_needs_more_than_one_finding():
    """The model takes a heading for a person now and then."""
    unclear, clear = "that is a success. is success here", "ask success"
    for told, hidden in (
        ("Success came.", False),
        ("Success Story came.", False),
        ("Success Moyo came.", True),
        ("my name is Success.", True),
    ):
        text, _, _ = said(f"{told}\n{unclear}\n{clear}", told.removeprefix("my name is ").split(" came")[0].rstrip("."))
        lines = text.splitlines()
        assert (lines[1] == unclear) is not hidden and lines[1].startswith("that is a success.")
        assert "success" not in lines[2]


def test_a_month_and_a_word_nobody_is_called():
    text, _, _ = said(
        "May Okoro and Trust Moyo.\nask may. ask trust. in may. i trust it, may stay", "May Okoro", "Trust Moyo"
    )
    line = text.splitlines()[1]
    assert re.fullmatch(r"ask (?!may)\w+\. ask (?!trust)\w+\. in may\. i trust it, may stay", line)


def test_a_name_that_is_also_a_word_is_hidden_where_it_is_written_like_a_name():
    text, _, _ = said("Mark Rose signed. Ask Mark about it. Mark said yes, and so did Rose.", "Mark Rose")
    assert "Mark" not in text and "Rose" not in text


def test_a_word_the_request_itself_uses_as_a_word_stays():
    text, _, _ = said(
        "Deposit Clause was found. The deposit is due; pay deposit as the clause of 2024 says.", "Deposit Clause"
    )
    assert text.endswith("The deposit is due; pay deposit as the clause of 2024 says.")


@pytest.mark.parametrize(
    ("written", "left"),
    [
        ("Sharmaji called", "ji called"),
        ("SHARMAJI called", "JI called"),
        ("Rohanbhai called", "bhai called"),
        ("rohansharma_99 posted", "_99 posted"),
        ("see www.ROHANSHARMA.com", ".com"),
        ("rohansharma99", "99"),
    ],
)
def test_a_name_written_together_with_something_else_is_hidden(written, left):
    text, _, side = said(f"Rohan Sharma. {written}", "Rohan Sharma")
    assert not re.search("rohan|sharma", text, re.I) and text.endswith(left)
    assert len(set(re.findall(r"<PERSON_\w+>", side.display))) == 1


def test_a_hindi_name_with_a_joined_word_is_hidden():
    text, _, _ = said("रोहन शर्मा। शर्माजी आए, रोहनने कहा, रोहनको दो", "रोहन शर्मा")
    first, last = text.split("।")[0].split()
    assert text.split("। ")[1] == f"{last}जी आए, {first}ने कहा, {first}को दो"


def test_a_name_that_only_ends_like_a_title_stays_whole():
    text, _, _ = said("Balaji met Rohan Sharma. Balaji left.", "Balaji", "Rohan Sharma")
    assert text.split()[0] == text.split()[4] and not text.split()[0].endswith("ji")


def test_two_short_names_are_not_looked_for_as_one_word():
    assert said("Jo An met joan.", "Jo An")[0].endswith("met joan.")


def test_a_surname_used_like_an_adjective_is_still_a_surname():
    text, _, _ = said("the sharma lease was signed by Rohan Sharma", "Rohan Sharma")
    assert "sharma" not in text.lower()


def test_a_tools_name_field_does_not_turn_its_words_into_people():
    inner = json.dumps({"name": "notes", "to": [{"name": "Quarterly Sales Report"}]})
    asked = request(
        {"role": "tool", "tool_call_id": "c", "content": inner}, user("Put the notes in a sales report, notes first.")
    )
    assert content(run(asked)[0]) == "Put the notes in a sales report, notes first."


def test_a_surname_alone_is_the_same_person():
    text, answer, side = said(
        "Rohan Sharma signed the lease. How much does Sharma owe? And Rohan? SHARMA, Mr. Sharma, Rohan's flat",
        "Rohan Sharma", "Mr. Sharma", answer="Sharma owes two months.",
    )  # fmt: skip
    first, last = text.split()[:2]
    assert text == (
        f"{first} {last} signed the lease. How much does {last} owe? And {first}? "
        f"{last.upper()}, Mr. {last}, {first}'s flat"
    )
    assert answer == f"{last} owes two months."
    assert len(set(re.findall(r"<PERSON_\w+>", side.display))) == 1


def test_a_word_after_a_title_is_a_surname_in_the_whole_request():
    text, _, side = said("Mr. Sharma called. Sharma wants the deposit back.", "Mr. Sharma", "Sharma")
    assert text.split()[1].rstrip(".") == text.split()[3]
    assert len(set(re.findall(r"<PERSON_\w+>", side.display))) == 1


def steps(*texts, people=("Rohan Sharma", "Priya Sharma", "Mr. Sharma", "Sharma", "Rohan"), scrubber=None, run_id="r"):
    """Each text as a step of its own in one run: words of the training copy, and tags of the other."""
    scrubber = scrubber or Scrubber(knows(*people), KEY)
    out = [scrubber(run_id, request(user(t)), reply())[0] for t in texts]
    return [content(s).rstrip("?.").split() for s in out], [re.findall(r"<PERSON_\w+>", s.display) for s in out]


def test_a_surname_in_a_later_step_is_the_person_of_an_earlier_one():
    (first, second), (tag, again) = steps("Rohan Sharma signed.", "How much does Sharma owe?")
    assert second[3] == first[1] and again == tag


def test_a_full_name_in_a_later_step_is_the_person_an_earlier_one_called_by_surname():
    (first, second), (tag, again) = steps("Does Sharma owe?", "Rohan Sharma signed, as rohansharma.")
    assert first[1] == second[1] and again == tag * 2


def test_a_step_that_names_someone_else_of_that_surname_means_them():
    _, (rohan, priya, unclear) = steps(
        "Rohan Sharma signed.", "Priya Sharma paid. Sharma is happy.", "Does Sharma owe?"
    )
    assert priya[0] == priya[1] != rohan[0] and unclear[0] not in (*rohan, *priya)


def test_what_a_run_said_about_names_is_kept_as_hashes_and_for_a_limited_number_of_runs(monkeypatch):
    monkeypatch.setattr("distill_learning.scrub.REMEMBERED", 3)
    scrubber = Scrubber(knows("Rohan Sharma"), KEY)
    for n in range(10):
        steps("Rohan Sharma signed.", scrubber=scrubber, run_id=f"r{n}")
    assert list(scrubber._runs) == ["r7", "r8", "r9"]
    held = repr([vars(known) for known in scrubber._runs.values()]).lower()
    assert "rohan" not in held and "sharma" not in held


def test_a_run_with_very_many_names_makes_the_oldest_runs_be_forgotten(monkeypatch):
    monkeypatch.setattr("distill_learning.scrub.REMEMBERED", 5)
    scrubber = Scrubber(lambda t: [m.span() for m in re.finditer(r"Zed\w+ Qua\w+", t)], KEY)
    for n in range(4):
        steps(" ".join(f"Zed{chr(97 + i % 26)}{n} Qua{i}," for i in range(60)), scrubber=scrubber, run_id=f"r{n}")
    assert list(scrubber._runs) == ["r2", "r3"]


def test_a_surname_with_an_apostrophe_is_one_word():
    text, _, side = said("Mary-Jane O'Brien left. O'Brien's flat, O'BRIEN", "Mary-Jane O'Brien")
    last = text.split()[1]
    assert text.split()[3:] == [f"{last}'s", "flat,", last.upper()]
    assert len(set(re.findall(r"<PERSON_\w+>", side.display))) == 1


def test_a_surname_two_people_share_names_neither():
    text, _, side = said("Rohan Sharma and Priya Sharma. Sharma called.", "Rohan Sharma", "Priya Sharma")
    assert text.split()[1] == text.split()[4].rstrip(".") == text.split()[5]
    assert len(set(re.findall(r"<PERSON_\w+>", side.display))) == 3


def test_a_long_list_of_people_does_not_stall_it():
    people = [f"Zed{chr(97 + i // 26)}{chr(97 + i % 26)} Qua{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(400)]
    rows = "\n".join(f"{p}, +44 20 7946 {i:04}, account number {5010023456 + i}" for i, p in enumerate(people))
    known = re.compile("|".join(people))
    started = time.perf_counter()
    out = Scrubber(lambda t: [m.span() for m in known.finditer(t)], KEY)(
        "r", request(user(rows), user(rows.upper())), reply()
    )
    assert time.perf_counter() - started < 5
    assert out is not None and "zed" not in everything(out).lower()


def test_a_long_list_from_a_tool_does_not_stall_it():
    letters = [chr(97 + i // 676 % 26) + chr(97 + i // 26 % 26) + chr(97 + i % 26) for i in range(2000)]
    rows = [
        {
            "name": f"Zed{x} Qua{x[::-1]}",
            "phone": f"98{76000000 + i}",
            "email": f"u{i}@example.org",
            "account": 5010023456 + i,
        }
        for i, x in enumerate(letters)
    ]
    started = time.perf_counter()
    out = Scrubber(lambda t: [m.span() for m in re.finditer(r"Zed\w+ Qua\w+", t)], KEY)(
        "r", request({"role": "tool", "tool_call_id": "c", "content": json.dumps(rows)}), reply()
    )
    assert time.perf_counter() - started < 10  # it takes about 3 s here, and took 27 s before
    assert out is not None and not re.search(r"Zed|9876\d{6}|@example\.org", everything(out))


def test_a_name_at_the_end_of_a_hindi_sentence_is_hidden_again():
    text, _, _ = said("आशा कुलकर्णी आईं। यह हैं आशा कुलकर्णी।", "आशा कुलकर्णी आईं"[:13])
    assert "कुलकर्णी" not in text and text.endswith("।")


def test_half_an_emoji_is_mended_so_that_the_text_can_be_stored():
    body = b'{"messages": [{"role": "user", "content": "cut here \\ud83d"}]}'
    out = run(body, stream({"content": "\ud83d"}, {"content": "\ude00"}))
    assert everything(out).encode() and "\U0001f600" in out[1].train


def broken(text):
    raise RuntimeError(text)


@pytest.mark.parametrize(
    ("req", "rep", "finder"),
    [
        (b"not json", reply(), names),
        (request(), reply(), names),
        (request(user({"odd": 1})), reply(), names),
        (request(user("hi")), b"", names),
        (request(user("hi")), b'{"error": "x"}', names),
        (request(user("hi")), stream({"content": "cut"}, finish=None), names),
        (request(user("hi")), b'data: {"error": {}}\n\n', names),
        (request(user("hi")), b"\xff\xfe", names),
        (request(user("Asha Kulkarni")), reply(), broken),
    ],
)
def test_anything_unclear_is_not_kept(req, rep, finder, caplog):
    assert Scrubber(finder, KEY)("r", req, rep) is None
    assert "Asha" not in caplog.text


def test_stand_ins_are_never_a_usable_detail():
    originals = {
        "PHONE": ["9876543210", "+91 98765 43210", "+91 (0)22 2654 3210", "०९८७६५४३२१०", "098-765-4321"],
        "AADHAAR": ["2363 1234 5678"], "CARD": ["4111-1111-1111-1111"], "PAN": ["ABCPD1234E", "abcpd1234e"],
        "GSTIN": ["27ABCPD1234E1Z5"], "VEHICLE": ["MH 12 AB 1234"], "SSN": ["123-45-6789"],
        "IBAN": ["GB29 NWBK 6016 1331 9268 19", "de89370400440532013000"], "DRIVING_LICENCE": ["MH12 20110012345"],
    }  # fmt: skip
    for n in range(300):
        s = StandIns(KEY, f"run{n}")
        for kind, values in originals.items():
            for v in values:
                new = s.value(kind, v)
                assert len(new) == len(v) and new != v
                assert not [f for f in find(new) if f.kind == kind], (kind, v, new)


@pytest.mark.parametrize(
    ("value", "shape"),
    [
        ("+1 (415) 555-2671", r"\+1 \([2-9]\d\d\) 555-01\d\d"),
        ("415.555.2671", r"[2-9]\d\d\.555\.01\d\d"),
        ("+91 98765 43210", r"\+91 10\d{3} \d{5}"),
        ("98765\u00a043210", r"10\d{3}\u00a0\d{5}"),
        ("+91 (0)22 2654 3210", r"\+91 \(0\)10 \d{4} \d{4}"),
        ("+44 20 7946 0958", r"\+44 00 \d{4} \d{4}"),
        ("+971 50 123 4567", r"\+971 00 \d{3} \d{4}"),
        ("0044 20 7946 0958", r"0044 00 \d{4} \d{4}"),
    ],
)
def test_a_stand_in_phone_keeps_its_country_and_is_nobodys(value, shape):
    for n in range(100):
        assert re.fullmatch(shape, StandIns(KEY, f"run{n}").value("PHONE", value))


def test_one_phone_written_in_two_ways_is_one_phone():
    s = StandIns(KEY, "r")
    for a, b in [("+91 98765 43210", "9876543210"), ("+1 (415) 555-2671", "415-555-2671")]:
        assert s.tag("PHONE", a) == s.tag("PHONE", b)
        assert plain(s.value("PHONE", a)).endswith(plain(s.value("PHONE", b)))


def test_a_stand_in_iban_never_passes_its_check():
    for n in range(500):
        new = StandIns(KEY, f"run{n}").value("IBAN", "GB29 NWBK 6016 1331 9268 19")
        assert re.fullmatch(r"GB\d\d [A-Z]{4}( \d{4}){3} \d\d", new) and iban_check(new.replace(" ", "")) != 1


@pytest.mark.parametrize("piece", ["", " ", "9", "98-", "AB", "a.", "१२"])
def test_leftover_pieces_of_overlapping_finds_are_replaced_too(piece):
    kinds = "PHONE AADHAAR CARD PAN GSTIN IFSC VEHICLE PASSPORT PERSON UPI EMAIL SSN IBAN VOTER_ID DRIVING_LICENCE"
    for kind in (*kinds.split(), "BANK_ACCOUNT", "ID_NUMBER"):
        assert StandIns(KEY, "r").value(kind, piece) is not None


def test_a_person_never_stands_in_for_themselves():
    r = random.Random(1)
    for n in range(300):
        name = r.choice(["Kabir", "Isha Jain", "आकाश जैन", "KIRAN", "K. Shetty"])
        new = StandIns(KEY, f"r{n}").value("PERSON", name)
        assert not {w for w in name.split() if len(w) > 2} & set(new.split())


def test_long_text_is_read_in_overlapping_pieces():
    text = " ".join(f"word{i}" for i in range(400)) + "x" * 2000
    pieces = windows(text)
    assert all(text[at : at + len(p)] == p and len(p) <= 600 for at, p in pieces)
    covered = {i for at, p in pieces for i in range(at, at + len(p))}
    assert covered == set(range(len(text)))
    for (a, p), (b, _) in itertools.pairwise(pieces):
        assert b > a and a + len(p) - b >= 90


class Model:
    calls = 0

    def predict_entities(self, text, labels, threshold):
        self.calls += 1
        return [{"start": m.start(), "end": m.end()} for m in re.finditer("Rohan", text)]


def test_name_finder_maps_positions_back_and_remembers():
    model = Model()
    finder = NameFinder(model)
    text = " ".join(f"a{i}" for i in range(200)) + " Rohan" + "".join(f" c{i}" for i in range(400))
    at = text.index("Rohan")
    assert finder(text) == [(at, at + 5)] == finder(text)
    assert model.calls == len(windows(text)) > 3
    assert finder(text + " and more") == [(at, at + 5)]
    assert model.calls == len(windows(text)) + 1  # only the last piece is new


def test_no_planted_detail_reaches_the_disk(tmp_path):
    canaries = ["Asha Kulkarni", "9876543210", "asha.k@example.org", "ABCPD1234E", "hunter2secret", "आशा कुलकर्णी"]
    store = TraceStore(tmp_path / "t.duckdb", Scrubber(names, KEY), clock=lambda: 1000.0)
    text = "Asha Kulkarni 9876543210 asha.k@example.org ABCPD1234E password: hunter2secret आशा कुलकर्णी"
    values = {
        "tenant": "t", "app": "a", "at": 1000.0, "endpoint": "chat/completions", "model": "m", "route": "original",
        "status": 200, "streamed": True, "completed": True, "total_ms": 1.0, "upstream_ms": 1.0, "overhead_ms": 0.1,
        "first_byte_ms": 1.0, "keep": Keep.CONTENT, "request_body": request(user(text)),
        "response_body": stream(*({"content": c} for c in text)),
    }  # fmt: skip
    store.write([CaptureEvent(request_id=f"r{i}", **values) for i in range(5)])
    assert len(store.training_rows("t")) == 5
    store.close()
    disk = b"".join(f.read_bytes() for f in tmp_path.iterdir())
    for c in canaries:
        assert c.encode() not in disk and json.dumps(c).strip('"').encode() not in disk


class Eager:
    """A name model that, like the real one, takes every word for a person as a name."""

    def predict_entities(self, text, labels, threshold):
        found = re.finditer(r"\b(?:[Yy]ou|users?|[Aa]ssistant|staff|Asha Kulkarni)\b", text)
        return [{"start": m.start(), "end": m.end()} for m in found]


def test_an_apps_own_words_survive_while_the_name_in_them_does_not():
    said = "You answer the user's questions. Assistant: ask the staff.\nuser: I'm Asha Kulkarni"
    asked, _ = Scrubber(NameFinder(Eager()), KEY)("r", request(user(said)), reply())
    assert content(asked).startswith("You answer the user's questions. Assistant: ask the staff.\nuser: I'm ")
    assert "Asha" not in everything((asked,)) and asked.tags == ("PERSON",)


@pytest.mark.parametrize("text", ["You", "user's", "the users", "Customers and staff", "आप", "you’re"])
def test_words_for_people_in_general(text):
    assert is_nobody(text)


@pytest.mark.parametrize("text", ["Asha", "user Asha", "Dr. Rao", "manager ravi", "the Khans", "आशा", "", "42"])
def test_anything_with_more_in_it_is_still_a_name(text):
    assert not is_nobody(text)


def test_no_name_we_know_of_is_on_the_lists():
    from distill_evals import pii_set, word_names

    lists = [
        half for all_ in (pii_set.FIRST, pii_set.LAST, word_names.FIRST, word_names.LAST) for half in all_.values()
    ]
    names = {w.casefold() for half in lists for w in half}
    names |= {w for half in pii_set.NAGARI.values() for full in half for w in full.split()}
    assert not names & NO_NAME


@pytest.mark.parametrize(
    ("before", "found"),
    [
        ("Can the ", "housekeeper"), ("who is a ", "homeowner"), ("", "senior leadership"), ("", "the second one"),
        ("", "children under 6"), ("", "Older adults"), ("", "I'm a renter"), ("", "relatives who aren’t my spouse"),
        ("", "school‑age children"), ("see ", "GV.OC-01"), ("", "my neighbor"), ("", "25 yr old man"),
    ],
)  # fmt: skip
def test_a_description_is_no_name(before, found):
    assert is_description(f"{before}{found} pays", len(before), len(before + found))


@pytest.mark.parametrize(
    ("before", "found"),
    [
        ("", "young"), ("ask ", "hill"), ("", "simple"), ("is ", "housekeeper"), ("my ", "divine"),  # a word alone
        ("", "Young"), ("the ", "Hill"), ("", "Grace Hill"), ("", "Tax Harper"), ("", "SENIOR LEADERSHIP"),
        ("", "simple bisht"), ("", "my friend rohan"), ("the ", "sharma"), ("", "mr young"), ("", "राघव"), ("", ""),
        ("", "rohan99"), ("", "42 Asha"),
    ],
)  # fmt: skip
def test_what_may_be_somebody_is_no_description(before, found):
    assert not is_description(f"{before}{found} pays", len(before), len(before + found))


def test_no_full_name_we_know_of_is_a_description():
    from distill_evals import pii_set, word_names

    for lists in (pii_set, word_names):
        for half in lists.FIRST:
            for name in (f"{f} {last}" for f in lists.FIRST[half] for last in lists.LAST[half]):
                assert not is_description(name.lower(), 0, len(name)) and not is_description(name, 0, len(name))


def test_a_description_is_left_alone_and_the_name_beside_it_is_not():
    said = "Older adults and the housekeeper ask rohan hill. Is housekeeper a job? hill says so."
    model = Sees("Older adults", "housekeeper", "rohan hill")
    asked, _ = Scrubber(NameFinder(model), KEY)("r", request(user(said)), reply())
    assert content(asked).startswith("Older adults and the housekeeper ask ")
    assert "rohan" not in content(asked)


def test_the_lists_of_common_words():
    assert {"provider", "because", "communicate", "identity"} <= NOBODY
    assert {"found", "return", "heard", "word"} <= RARELY and not NOBODY & RARELY
    # first names in India, however rare elsewhere, and family names that are common there
    people = set("lucky sunny happy honey baby simple princess lovely barman dash".split())
    assert not (NOBODY | RARELY | LESS_COMMON) & people
    assert {"homeowner", "lessee"} <= LESS_COMMON and not LESS_COMMON & (NOBODY | RARELY)


class Sees:
    """A name model that finds exactly these words, wherever they are."""

    def __init__(self, *words):
        self.words = words

    def predict_entities(self, text, labels, threshold):
        found = (m for w in self.words for m in re.finditer(rf"\b{re.escape(w)}\b", text))
        return [{"start": m.start(), "end": m.end()} for m in found]


def test_a_word_nobody_is_called_changes_nothing():
    asks = 'Name the provider. Return ONLY JSON: {"provider": "...", "choices": 1}'
    said = "The Authorized Provider files it. Provider and Choices are defined below."
    model = Sees("Authorized Provider", "Provider", "Choices", "Identity Provider")
    asked, answered = Scrubber(NameFinder(model), KEY)(
        "r", request(user(asks + said)), reply('{"provider": "Choices"}')
    )
    assert content(asked) == asks + said and not asked.tags and not answered.tags
    assert json.loads(answered.train)["choices"][0]["message"]["content"] == '{"provider": "Choices"}'


def test_what_is_left_of_a_finding_beside_an_address_is_nobody():
    asked, _ = Scrubber(NameFinder(Sees("Bhai rohan.gill")), KEY)(
        "r", request(user("Bhai rohan.gill@upi pe bhejo")), reply()
    )
    assert content(asked).startswith("Bhai ") and content(asked).endswith(" pe bhejo") and asked.tags == ("UPI",)


def test_a_person_with_such_a_word_in_their_name_is_hidden():
    said = "John Provider called. provider is a word here."
    asked, _ = Scrubber(NameFinder(Sees("John Provider")), KEY)("r", request(user(said)), reply())
    assert "John" not in everything((asked,)) and content(asked).endswith("provider is a word here.")


def test_a_word_that_is_a_name_of_few_is_hidden_where_it_is_written_like_one():
    said = "Asha Found signed. If they found it, return it. Ask Found about it."
    asked, _ = Scrubber(NameFinder(Sees("Asha Found")), KEY)("r", request(user(said)), reply())
    assert "If they found it, return it. Ask " in content(asked) and "Found" not in content(asked)


def test_the_chat_formats_own_fields_are_never_somebody():
    said = "Message Choices is a person here, and so is Content."
    model = Sees("Message Choices", "Content", "Function")
    out = Scrubber(NameFinder(model), KEY)("r", request(user(said)), reply())
    assert json.loads(out[1].train)["choices"][0]["message"]["content"] == "ok"


@pytest.mark.parametrize(
    "said",
    [
        "hi my name is lucky bisht, i need help",
        "my name is Lucky and I need help",
        "my name's lucky",
        "mera naam lucky bisht hai aur",
        "main lucky bisht bol raha hoon",
        "500 bhej do, lucky ke naam se",
        "lucky ka PAN kya hai",
    ],
)
def test_people_who_say_what_they_are_called(said):
    ((start, end),) = introduced(said)
    assert said[start:end].casefold() in ("lucky", "lucky bisht")


@pytest.mark.parametrize(
    "said",
    [
        "my name is on the lease",
        "my name is not spelled right",
        "the file name is report",
        "mera naam galat hai",
        "mera naam kya hai",
        "company ke naam se",
        "policy ka number kya hai",
        "Bhai ka number bhejo",
        "main kya bol raha hoon",
        "The main idea is written there.",
    ],
)
def test_and_those_who_do_not(said):
    assert introduced(said) == []


def test_somebody_called_baby_and_a_baby():
    finder = NameFinder(Sees("baby", "Baby", "a baby"))
    said = "Baby signed it. is a baby seat included for my baby"
    assert [said[a:b] for a, b in finder(said)] == ["Baby"]
    asked, _ = Scrubber(finder, KEY)("r", request(user("mera naam baby thomas hai"), user("can baby leave")), reply())
    assert "baby" not in asked.train and "thomas" not in asked.train


@pytest.mark.parametrize(
    ("text", "again"),
    [
        ("please look up the claim of gold banda", "please look up the claim of Gold Banda"),
        ("price mehta here. my sister hope iyer", "Price Mehta here. my sister Hope Iyer"),
        ("what does the price kitna hai mean", None),
        ("the price can go up", None),
        ("a rise of the price kerala", None),
        ("see land banda", None),  # nothing says that a name begins here
        ("mail of land banda@x.org", None),
        # One word that is more a name than a word
        ("is blessing in today", "is Blessing in today"),
        ("card mein suman aur kalpana ka naam", "card mein Suman aur Kalpana ka naam"),
        ("suman ji ki umar kya hai", "Suman ji ki umar kya hai"),
        ("we need the blessing of the council", None),
        ("The rules came late. Every new tenant pays, " * 4 + "with blessing in full.", None),  # who writes with care
    ],
)
def test_small_words_that_may_be_a_name_are_asked_about_again_with_capitals(text, again):
    assert asked_again(text)[0] == (again or text)


def test_the_longer_of_two_findings_stays():
    """The model may see "victor uzoma" at first, and with a capital only "Victor"."""

    class Both:
        def predict_entities(self, piece, labels, threshold):
            name = "Victor" if "Victor" in piece else "victor uzoma"
            return [{"start": (at := piece.index(name)), "end": at + len(name), "score": 0.9}]

    said = "please help. im victor uzoma"
    assert [said[a:b] for a, b in NameFinder(Both())(said)] == ["victor uzoma"]


def test_a_name_in_small_letters_that_the_model_only_knows_with_capitals():
    said = "please look up the claim of gold banda. gold says it is late. is gold taxed. the gold is mine"
    asked, _ = Scrubber(NameFinder(Sees("Gold Banda", "Late")), KEY)("r", request(user(said)), reply())
    first, last = re.match(r"please look up the claim of (\w+) (\w+)\.", content(asked)).groups()
    assert content(asked) == said.replace("gold says", f"{first} says").replace("is gold", f"is {first}").replace(
        "gold banda", f"{first} {last}"
    )
    assert {first, last}.isdisjoint({"gold", "banda"})


@pytest.mark.parametrize(
    ("text", "whole"),
    [
        ("Praise Joseph is my neighbour", "Praise Joseph"),
        ("Praise Joseph's file", "Praise Joseph"),
        ("ask my neighbour Praise Joseph", "Praise Joseph"),
        ("Call Joseph and ask", "Joseph"),
        ("Joseph is here", "Joseph"),
        ("we asked Joseph", "Joseph"),
        ("Yesterday Joseph called", "Joseph"),
    ],
)
def test_the_first_name_before_a_family_name(text, whole):
    end = text.index("Joseph") + 6
    assert text[with_first_name(text, end - 6, end) : end] == whole
