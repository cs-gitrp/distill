"""A model provider that always takes 50 ms and does nothing else, so that it isn't what is being measured.

Plain asyncio: a web framework would need more time for a request than the gateway adds to it.
"""

import asyncio
import json
import re

TAKES_S = 0.05
LENGTH = re.compile(rb"\r\ncontent-length: *(\d+)", re.I)
SAID = json.dumps({
    "id": "x", "object": "chat.completion", "created": 1, "model": "big",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "word " * 100}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
}).encode()  # fmt: skip
REPLY = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(SAID), SAID)


class Provider(asyncio.Protocol):
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.line, self.came = transport, b""

    def data_received(self, data: bytes) -> None:
        self.came += data
        while True:
            head, whole, rest = self.came.partition(b"\r\n\r\n")
            size = int(found[1]) if (found := LENGTH.search(head)) else 0
            if not whole or len(rest) < size:
                return
            self.came = rest[size:]
            asyncio.get_running_loop().call_later(TAKES_S, self.line.write, REPLY)


async def main() -> None:
    server = await asyncio.get_running_loop().create_server(Provider, "0.0.0.0", 9000, backlog=4096)  # noqa: S104
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
