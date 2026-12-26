"""A made-up shop with an agent that serves its customers: something of every kind for environments to be tried on.

Its tools are one that searches, one that calculates, one that reads what a run can change, one that changes it, one
that writes to a person, and one that claims to depend on nothing but its arguments and doesn't. The agent is a few
rules, not a model. Everything here is invented, and a number measured on it says how the machinery works, never how
well a model does.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from distill_core.events import CaptureEvent, Keep, Links
from distill_core.store import Scrubbed, TraceStore
from distill_learning.exchange import read_reply, read_request

from distill_envs.arguments import words
from distill_envs.episodes import Chain, Found, read
from distill_envs.live import World
from distill_envs.replay import Kind

ARTICLES = {
    "returns": "Unused items can be sent back within 30 days. The refund takes 5 working days after we have them.",
    "shipping": "Orders above 499 ship free. Below that, shipping costs 60. Delivery takes 3 to 6 days.",
    "warranty": "Electronics have a 12 month warranty. Damage from water or a fall is not covered.",
    "gifts": "A gift card is valid for 24 months and can't be paid out in cash.",
    "invoice": "An invoice with a tax number can be asked for within 90 days of the purchase.",
}
FOUND_BY = {  # words the search knows an article by, besides its own
    "returns": "return send back unused",
    "shipping": "much delivery cost",
    "warranty": "broken length cover covered",
    "gifts": "long get",
    "invoice": "still get",
}
ASKED = {  # the way people put it; the last of each is close to it in words and about something else
    "returns": ("how do I return an unused item", "how can I return an item that is unused", "return an unused item"),
    "shipping": ("how much is shipping below 499", "what does shipping cost below 499", "how much does shipping cost"),
    "warranty": ("is water damage covered by the warranty", "does the warranty cover water damage", "warranty length"),
    "gifts": ("can I get cash for a gift card", "can a gift card be paid out in cash", "how long is a gift card valid"),
    "invoice": ("can I still get an invoice with a tax number", "how do I get an invoice", "tax number on an invoice"),
}
RATES = {"USD": 0.0119, "EUR": 0.0109, "GBP": 0.0094}
ITEMS = ("lamp", "kettle", "headphones", "backpack")
KINDS = {
    "search_help": Kind.READ,
    "convert": Kind.READ,
    "stock": Kind.READ,  # so its owner believes; it depends on the hour
    "get_order": Kind.STATE,
    "refund_order": Kind.WRITE,
    "email_customer": Kind.WRITE,
}
SYSTEM = "You serve the customers of a small shop. Look things up before you answer. Refund only what was paid."


def _tool(name: str, about: str, fields: dict[str, Any], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    takes = {
        "type": "object",
        "properties": fields,
        "required": [f for f in fields if f not in optional],
        "additionalProperties": False,
    }
    return {"type": "function", "function": {"name": name, "description": about, "parameters": takes}}


ORDER = {"type": "string", "description": "Such as C-1001", "pattern": "^C-[0-9]+$"}
TOOLS = (
    _tool("search_help", "Finds the help article for a question", {"query": {"type": "string"}}),
    _tool(
        "convert",
        "Converts rupees",
        {"amount": {"type": "number"}, "to": {"type": "string", "enum": [*RATES]}},
    ),
    _tool("stock", "How many of an item are left", {"item": {"type": "string", "enum": [*ITEMS]}}),
    _tool("get_order", "Looks an order up", {"order_id": ORDER}),
    _tool(
        "refund_order",
        "Pays money back",
        {"order_id": ORDER, "amount": {"type": "number"}, "reason": {"type": "string", "default": "returned"}},
        optional=("reason",),
    ),
    _tool("email_customer", "Writes to the customer", {"order_id": ORDER, "text": {"type": "string"}}),
)


def shop(start: Mapping[str, Any]) -> World:
    """A private copy of the shop, as `live.Live` starts it. `start` holds the orders and the hour."""
    orders: dict[str, dict[str, Any]] = json.loads(json.dumps(start["orders"]))
    sent: list[list[str]] = []

    def search_help(query: str) -> str:
        asked = set(words(query))
        return ARTICLES[max(ARTICLES, key=lambda k: len(asked & set(words(f"{ARTICLES[k]} {FOUND_BY[k]}"))))]

    def convert(amount: float, to: str) -> dict[str, Any]:
        return {"amount": round(amount * RATES[to], 2), "currency": to}

    def stock(item: str) -> dict[str, Any]:
        return {"item": item, "left": (len(item) * 7 + int(start["hour"])) % 40}

    def get_order(order_id: str) -> dict[str, Any]:
        return {"order_id": order_id, **orders[order_id]} if order_id in orders else {"error": "no such order"}

    def refund_order(order_id: str, amount: float, reason: str = "returned") -> dict[str, Any]:
        order = orders.get(order_id)
        if order is None or not 0 < amount <= order["paid"] - order["refunded"]:
            return {"error": "that can't be refunded"}
        order["refunded"] += amount
        order["status"] = "refunded"
        return {"refunded": amount, "reason": reason}

    def email_customer(order_id: str, text: str) -> str:
        sent.append([order_id, text])
        return "sent"

    tools = (search_help, convert, stock, get_order, refund_order, email_customer)
    return World({t.__name__: t for t in tools}, lambda: {"orders": orders, "sent": sent})


def start_of(seed: int) -> dict[str, Any]:
    """How the shop stands when run number `seed` begins."""
    r = random.Random(seed)  # noqa: S311 (not for secrets)
    orders = {
        f"C-{1000 + seed}": {
            "item": r.choice(ITEMS),
            "status": r.choice(("on its way", "delivered")),
            "paid": float(r.randrange(200, 5000)),
            "refunded": 0.0,
        }
    }
    return {"orders": orders, "hour": seed}


def _turns(seed: int) -> tuple[str, Iterator[list[tuple[str, dict[str, Any]]]], Any]:
    """What the customer writes, the calls the agent makes turn by turn, and how it ends."""
    r, start = random.Random(seed * 7 + 1), start_of(seed)  # noqa: S311
    ((code, order),) = start["orders"].items()
    topic = r.choice([*ARTICLES])
    query = r.choice(ASKED[topic])
    if r.random() < 0.3:
        query = r.choice((query.capitalize() + "?", query.upper(), f"  {query}", query + "??"))
    amount, to, item, paid = float(r.choice((100, 250, 999))), r.choice([*RATES]), r.choice(ITEMS), order["paid"]
    look, find = ("get_order", {"order_id": code}), ("search_help", {"query": query})
    note = {"order_id": code, "text": f"We have refunded {paid:.2f} for order {code}."}
    refund = ("refund_order", {"order_id": code, "amount": paid, "reason": "returned"})
    tasks: list[tuple[str, list[list[tuple[str, dict[str, Any]]]], str]] = [
        (f"Where is my order {code}?", [[look]], "Order {order_id} is {status}. You paid {paid:.2f}."),
        (f"I sent {code} back, please refund it.", [[look], [refund], [("email_customer", note)], [look]],
         "I have refunded {refunded:.2f} for order {order_id}."),
        (f"{query}?", [[find]], "{text}"),
        (f"What is {amount:g} rupees in {to}?", [[("convert", {"amount": amount, "to": to})]],
         "That is {amount:.2f} {currency}."),
        (f"Where is {code}, and {query}?", [[look, find]], "Order {order_id} is {status}. {text}"),
        (f"Do you still have a {item}?", [[("stock", {"item": item})]], "Yes, {left} of the {item} are left."),
        ("Thanks, that's all.", [], "You're welcome!"),
    ]  # fmt: skip
    asked, turns, ends = tasks[seed % len(tasks)]
    return asked, iter(turns), ends


def unscrubbed(events: Iterable[CaptureEvent], chains: Sequence[Chain] = ()) -> Found:
    """The episodes in made-up traffic, by way of the real store. Nothing is taken out of the texts: only for traffic
    in which nobody is real."""

    def as_it_is(_: str, request: bytes, reply: bytes) -> tuple[Scrubbed, Scrubbed]:
        asked, said = (json.dumps(x, ensure_ascii=False) for x in (read_request(request), read_reply(reply)))
        return Scrubbed(asked, asked, ()), Scrubbed(said, said, ())

    kept = list(events)
    store = TraceStore(":memory:", as_it_is, clock=lambda: max((e.at for e in kept), default=0.0), source="synthetic")
    try:
        store.write(kept)
        rows = [r for tenant in sorted({e.tenant for e in kept}) for r in store.training_rows(tenant)]
    finally:
        store.close()
    return read(rows, chains=chains)


def runs(n: int, first: int = 0, at: float = 1_798_000_000.0) -> Iterator[CaptureEvent]:
    """The calls of `n` runs as the gateway hands them on. Some replies are streamed, some requests are sent twice,
    some runs have a call beside the loop."""
    for seed in range(first, first + n):
        yield from _run(seed, at + seed * 3600)


def _run(seed: int, at: float) -> Iterator[CaptureEvent]:
    asked, turns, ends = _turns(seed)
    world = shop(start_of(seed))
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": asked}]
    known: dict[str, Any] = {}
    made = 0

    def event(body: dict[str, Any], reply: bytes) -> CaptureEvent:
        nonlocal made
        made += 1
        return CaptureEvent(
            request_id=f"r{seed}-{made}", tenant="made-up", app="shop", at=at + made, endpoint="chat/completions",
            model="rules", route="original", status=200, streamed=reply.startswith(b"data:"), completed=True,
            total_ms=300.0, upstream_ms=200.0, overhead_ms=0.2, first_byte_ms=210.0, keep=Keep.CONTENT,
            run_id=f"run{seed}", links=Links(user=f"u{seed % 40}", conversation=f"c{seed}"),
            request_body=json.dumps(body).encode(), response_body=reply,
        )  # fmt: skip

    def ask(message: dict[str, Any]) -> Iterator[CaptureEvent]:
        body = {"model": "rules", "messages": messages, "tools": TOOLS}
        yield event(body, _reply(message, streamed=(seed + made) % 3 == 0))
        if (seed + made) % 11 == 0:
            yield event(body, _reply(message, streamed=False))

    if seed % 5 == 0:
        title = {"model": "rules", "messages": [{"role": "user", "content": f"Give this chat a title: {asked}"}]}
        yield event(title, _reply({"role": "assistant", "content": "A question about an order"}, streamed=False))
    for turn, calls in enumerate(turns):
        wanted = [
            {"id": f"call_{turn}_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(given)}}
            for n, (name, given) in enumerate(calls)
        ]
        message = {"role": "assistant", "content": None, "tool_calls": wanted}
        yield from ask(message)
        messages.append(message)
        for call, (name, given) in zip(wanted, calls, strict=True):
            result = world.tools[name](**given)
            known |= result if isinstance(result, dict) else {"text": result}
            text = result if isinstance(result, str) else json.dumps(result)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
    yield from ask({"role": "assistant", "content": ends.format(**known)})


def _reply(message: dict[str, Any], streamed: bool) -> bytes:
    why = "tool_calls" if message.get("tool_calls") else "stop"
    if not streamed:
        return json.dumps({"choices": [{"index": 0, "message": message, "finish_reason": why}]}).encode()
    pieces: list[dict[str, Any]] = []
    for n, c in enumerate(message.get("tool_calls") or ()):
        given = c["function"]["arguments"]
        head = {"index": n, "id": c["id"], "type": "function", "function": {"name": c["function"]["name"]}}
        pieces += [{"tool_calls": [head | {"function": {"name": c["function"]["name"], "arguments": given[:7]}}]}]
        pieces += [{"tool_calls": [{"index": n, "function": {"arguments": given[7:]}}]}]
    said = message.get("content") or ""
    pieces += [{"content": said[i : i + 9]} for i in range(0, len(said), 9)]
    lines = [json.dumps({"choices": [{"index": 0, "delta": p, "finish_reason": None}]}) for p in pieces]
    lines.append(json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": why}]}))
    return "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"]).encode()
