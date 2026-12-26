"""The server for the protocol project's own checks: made-up records, and a key added to every request, because the
suite and the inspector's checks can't send one. Never started for anything else.

python mcp/tests/conformance_server.py 8766
"""

import sys
import tempfile
from pathlib import Path

import uvicorn
from distill_mcp.api import Distill
from distill_mcp.server import http_app
from helper_mcp import URL, WEB, Wire, call, distill_server, small_model


def with_test_keys(app):
    async def asked(scope, receive, send):
        if scope["type"] == "http":
            keys = [(b"authorization", f"Bearer {WEB.reading}".encode()), (b"x-distill-app-key", WEB.app.encode())]
            scope = scope | {"headers": [*scope["headers"], *keys]}
        await app(scope, receive, send)

    return asked


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        distill = Distill(URL, Wire(distill_server(Path(folder), call(1), call(2), routes=small_model())))
        uvicorn.run(with_test_keys(http_app(distill)), port=int(sys.argv[1]), log_level="warning")
