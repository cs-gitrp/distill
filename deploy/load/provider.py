"""A model provider that takes 50 ms, or as long as a request says ("take 5 s"), and does nothing else, so that it
isn't what is being measured.

    POST ...      an answer after that time. "stream 20 KB for r7" gets that many bytes as a stream, made from the name,
                  so that the reader can work out by itself what it has to get
    GET /seen     who asked since the last "GET /new", by address, and how many calls of each were open at once. Streams
                  and what only warms up are counted apart

Plain asyncio: a web framework would need more time for a request than the gateway adds to it.
"""

import asyncio
import json
import re
from collections import Counter

LENGTH = re.compile(rb"\r\ncontent-length: *(\d+)", re.I)
CLOSE = re.compile(rb"\r\nconnection: *close", re.I)
TAKE = re.compile(rb"take ([\d.]+) s")
STREAM = re.compile(rb"stream (\d+) KB for (\w+)")
SAID = json.dumps({
    "id": "x", "object": "chat.completion", "created": 1, "model": "big",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "word " * 100}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
}).encode()  # fmt: skip
REPLY = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(SAID), SAID)
STREAMS = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
PIECE, PAUSE_S = 500, 0.01  # about what a fast model sends at a time


def pieces(kb: int, name: str) -> list[bytes]:
    """A streamed answer of exactly that size: numbered words, each with the name of who asked."""
    out, left, end = list[bytes](), kb * 1024, b"data: [DONE]\n\n"
    frame = '{"choices": [{"index": 0, "delta": {"content": "%s"}, "finish_reason": null}]}'
    for n in range(10**9):
        size = min(PIECE, left - len(end))
        room = size - len(f"data: {frame % ''}\n\n")
        if room < 20:  # the rest goes into the last one, as a comment that readers skip
            return [*out, b":" + b"." * (size - 3) + b"\n\n" + end if size >= 3 else b"\n" * size + end]
        words = (f"{name} {n} " * room)[:room]
        out.append(f"data: {frame % words}\n\n".encode())
        left -= size
    raise AssertionError


seen: dict[str, Counter[str]] = {"asked": Counter(), "streams": Counter(), "warm": Counter(), "most_open": Counter()}
now_open: Counter[str] = Counter()


class Provider(asyncio.Protocol):
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.line, self.came, self.open, self.close = transport, b"", 0, False
        self.who = str((transport.get_extra_info("peername") or ("?",))[0])

    def connection_lost(self, exc: Exception | None) -> None:
        now_open[self.who] -= self.open
        self.open = 0

    def data_received(self, data: bytes) -> None:
        self.came += data
        while True:
            head, whole, rest = self.came.partition(b"\r\n\r\n")
            size = int(found[1]) if (found := LENGTH.search(head)) else 0
            if not whole or len(rest) < size:
                return
            body, self.came = rest[:size], rest[size:]
            self.close = bool(CLOSE.search(head))
            if head.startswith(b"GET "):
                self._tell(head)
            else:
                self._answer(body)

    def _tell(self, head: bytes) -> None:
        if head.startswith(b"GET /new "):
            for counted in seen.values():
                counted.clear()
        about = json.dumps(seen | {"open": +now_open}).encode()
        self.line.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%s" % (len(about), about))

    def _answer(self, body: bytes) -> None:
        stream = STREAM.search(body)
        seen["streams" if stream else "warm" if b'"warm ' in body else "asked"][self.who] += 1
        self.open += 1
        now_open[self.who] += 1
        seen["most_open"][self.who] = max(seen["most_open"][self.who], now_open[self.who])
        seconds = float(asked[1]) if (asked := TAKE.search(body)) else 0.05
        if stream:
            asyncio.get_running_loop().call_later(seconds, self._stream, pieces(int(stream[1]), stream[2].decode()))
        else:
            asyncio.get_running_loop().call_later(seconds, self._end, REPLY)

    def _stream(self, left: list[bytes], at: int = 0) -> None:
        if self.line.is_closing():
            return
        piece = b"%x\r\n%s\r\n" % (len(left[at]), left[at])
        if at + 1 == len(left):
            return self._end((STREAMS if not at else b"") + piece + b"0\r\n\r\n")
        self.line.write((STREAMS if not at else b"") + piece)
        asyncio.get_running_loop().call_later(PAUSE_S, self._stream, left, at + 1)

    def _end(self, last: bytes) -> None:
        if self.line.is_closing():  # who asked has hung up, and is no longer counted
            return
        self.line.write(last)
        now_open[self.who] -= 1
        self.open -= 1
        if self.close and not self.open:
            self.line.close()


async def main() -> None:
    server = await asyncio.get_running_loop().create_server(Provider, "0.0.0.0", 9000, backlog=4096)  # noqa: S104
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
