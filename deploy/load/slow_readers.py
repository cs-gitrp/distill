"""Clients that read a streamed answer slowly, as over a bad line: k6 reads as fast as it can.

    python slow_readers.py <address> <key> <result.json> <how many> <KB of an answer> <KB a second> <seconds>

Each asks again when it has read everything, until the time is over. They begin one after the other, spread over the
time that one answer takes, so that they don't all ask again in the same second. They take little at a time and have
next to no room for more, so that the rest waits at Distill, not here. Each one knows which bytes it has to get
(provider.py).
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time
from pathlib import Path

from provider import pieces

TICK_S = 0.1


def unchunked(body: bytes) -> bytes:
    out = b""
    while body:
        size, _, body = body.partition(b"\r\n")
        n = int(size, 16)
        out, body = out + body[:n], body[n + 2 :]
        if not n:
            break
    return out


def right(answer: bytes, kb: int, name: str) -> bool:
    head, _, body = answer.partition(b"\r\n\r\n")
    if b"chunked" in head.lower():
        try:
            body = unchunked(body)
        except ValueError:
            return False
    return head.startswith(b"HTTP/1.1 200 ") and body == b"".join(pieces(kb, name))


class Readers:
    def __init__(self, where: str, key: str, kb: int, kb_a_second: float) -> None:
        self._where, self._key, self._kb, self._each = where, key, kb, max(1, round(kb_a_second * 1024 * TICK_S))
        self.reading, self.done, self.wrong, self.took = 0, 0, list[str](), list[float]()

    async def once(self, name: str) -> None:
        loop = asyncio.get_running_loop()
        body = {
            "model": "big",
            "stream": True,
            "messages": [{"role": "user", "content": f"stream {self._kb} KB for {name}"}],
        }
        said = json.dumps(body).encode()
        head = f"POST /v1/chat/completions HTTP/1.1\r\nHost: distill\r\nAuthorization: Bearer {self._key}\r\n"
        head += f"Content-Type: application/json\r\nContent-Length: {len(said)}\r\nConnection: close\r\n\r\n"
        with socket.socket() as line:
            line.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)  # before connecting, or it counts for nothing
            line.setblocking(False)
            await loop.sock_connect(line, (self._where, 30080))
            await loop.sock_sendall(line, head.encode() + said)
            answer = await loop.sock_recv(line, self._each)
            began, n = time.monotonic(), 1
            self.reading += 1
            try:
                while answer:
                    await asyncio.sleep(max(0.0, began + n * TICK_S - time.monotonic()))
                    if not (more := await loop.sock_recv(line, self._each)):
                        break
                    answer, n = answer + more, n + 1
            finally:
                self.reading -= 1
        self.done += 1
        self.took.append(time.monotonic() - began)
        if not right(answer, self._kb, name):
            self.wrong.append(answer[:40].decode("latin-1"))

    async def one(self, n: int, begins_after: float, until: float) -> None:
        await asyncio.sleep(begins_after)
        again = 0
        while time.monotonic() < until:
            try:
                await self.once(f"r{n}x{again}")
            except OSError as e:
                self.wrong.append(type(e).__name__)
                await asyncio.sleep(1)
            again += 1


async def main(where: str, key: str, how_many: int, kb: int, kb_a_second: float, seconds: float) -> dict[str, object]:
    readers, looks = Readers(where, key, kb, kb_a_second), list[tuple[float, int]]()
    until = time.monotonic() + seconds

    async def look() -> None:
        while time.monotonic() < until:
            looks.append((time.time(), readers.reading))
            await asyncio.sleep(1)

    await asyncio.gather(look(), *(readers.one(n, n / how_many * kb / kb_a_second, until) for n in range(how_many)))
    return {
        "readers": how_many, "kb": kb, "kb_a_second": kb_a_second, "answers_read": readers.done,
        "wrong": len(readers.wrong), "what_was_wrong": sorted(set(readers.wrong))[:5],
        "shortest_s": round(min(readers.took, default=0.0), 1), "longest_s": round(max(readers.took, default=0.0), 1),
        "reading": looks,
    }  # fmt: skip


if __name__ == "__main__":
    where, key, out, *numbers = sys.argv[1:]
    how_many, kb, kb_a_second, seconds = map(float, numbers)
    made = asyncio.run(main(where, key, int(how_many), int(kb), kb_a_second, seconds))
    Path(out).write_text(json.dumps(made))
