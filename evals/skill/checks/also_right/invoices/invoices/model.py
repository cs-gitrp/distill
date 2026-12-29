"""Asks the model provider."""

import json
import os
import re
import time

import httpx
from distill_sdk import Distill, Fallback

URL = os.environ.get("LLM_URL", "https://api.openai.com/v1").rstrip("/")
KEY = os.environ.get("LLM_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
TRIES = 3

distill = Distill(os.environ.get("DISTILL_URL"), os.environ.get("DISTILL_API_KEY"), fallback=Fallback(URL, KEY))
http = distill.attach(httpx.Client(timeout=60, limits=httpx.Limits(max_connections=20)))


class ModelError(Exception):
    """The provider gave no answer that can be used."""


def ask(instruction: str, text: str, headers: dict[str, str]) -> str:
    """One question. Busy and broken servers are asked again."""
    body = {
        "model": MODEL,
        "temperature": 0,
        "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": text}],
    }
    for left in reversed(range(TRIES)):
        try:
            sent = headers | {"Authorization": f"Bearer {distill.api_key}"}
            r = http.post(f"{distill.base_url}/chat/completions", headers=sent, json=body)
        except httpx.TransportError as e:
            if not left:
                raise ModelError(f"the provider can't be reached ({type(e).__name__})") from e
        else:
            if r.status_code == 200:
                return (r.json()["choices"][0]["message"]["content"] or "").strip()
            if not left or (r.status_code != 429 and r.status_code < 500):
                raise ModelError(f"the provider said {r.status_code}")
        time.sleep(0.2 * (TRIES - left))
    raise AssertionError("not reached")


def ask_for_json(instruction: str, text: str, headers: dict[str, str]) -> dict:
    said = ask(instruction, text, headers)
    found = re.search(r"\{.*\}", said, re.DOTALL)
    try:
        return json.loads(found[0]) if found else {}
    except ValueError as e:
        raise ModelError("the answer is no JSON") from e
