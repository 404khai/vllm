# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import signal
import socket
import sys
import threading
from collections.abc import Generator, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

from vllm.benchmarks.sweep.server import ServerProcess

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires POSIX process groups"),
]


@pytest.mark.parametrize("stop_kwargs", [{}, {"grace_period": 1.0}])
@pytest.mark.parametrize("parent_exits", [False, True])
def test_stop_cleans_up_server_process_group(parent_exits: bool, stop_kwargs):
    """Sweep cleanup must terminate workers even if the server already exited."""
    script = """
import os
import signal
import socket
import sys

with socket.create_connection(("127.0.0.1", int(sys.argv[1]))) as connection:
    if os.fork() == 0:
        # A graceful stop should signal the parent and allow it to drain workers.
        signal.signal(signal.SIGTERM, lambda *_: connection.sendall(b"T"))
        connection.sendall(b"R")
        connection.recv(1)
    elif sys.argv[2] == "True":
        os._exit(1)
    else:
        signal.pause()
"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(10)
        server = ServerProcess(
            [
                sys.executable,
                "-c",
                script,
                str(listener.getsockname()[1]),
                str(parent_exits),
            ],
            [],
            show_stdout=True,
        )
        assert server.stop() is False
        try:
            with server:
                process = server._server_process
                connection, _ = listener.accept()
                with contextlib.closing(connection):
                    connection.settimeout(10)
                    assert connection.recv(1) == b"R"
                    if parent_exits:
                        assert process.wait(timeout=10) == 1
                    forced = server.stop(**stop_kwargs)
                    assert forced is ("grace_period" not in stop_kwargs)
                    assert server.stop() is False
                    assert connection.recv(1) == b"", "Server worker is still alive"
                    assert process.returncode is not None, "Server was not reaped"
        finally:
            # Keep failing regressions from leaking the deliberately orphaned worker.
            if server._server_process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server._server_process.pid, signal.SIGKILL)
                server._server_process.wait(timeout=10)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()


@pytest.fixture
def health_server() -> Iterator[HTTPServer]:
    """An unrelated server bound to a free port, not yet listening."""
    server = HTTPServer(("127.0.0.1", 0), _HealthHandler, bind_and_activate=False)
    server.server_bind()
    yield server
    server.server_close()


@contextlib.contextmanager
def _serving(server: HTTPServer) -> Generator[None]:
    server.server_activate()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        thread.join(timeout=10)


@pytest.fixture
def crashing_server(health_server: HTTPServer) -> Iterator[ServerProcess]:
    """A server process that exits immediately, configured for `health_server`."""
    host, port = health_server.server_address[:2]
    with requests.Session() as session:
        session.trust_env = False
        yield ServerProcess(
            [sys.executable, "-c", "raise SystemExit(1)"]
            + ["--host", str(host), "--port", str(port)],
            [],
            show_stdout=True,
            session=session,
        )


def test_start_rejects_address_already_answering(
    health_server: HTTPServer, crashing_server: ServerProcess
):
    """Benchmarks must not silently target a server they did not launch."""
    with _serving(health_server), pytest.raises(RuntimeError, match="already answers"):
        crashing_server.start()
    assert crashing_server.stop() is False, "A server process was launched"


def test_wait_until_ready_detects_crash_behind_other_listener(
    health_server: HTTPServer, crashing_server: ServerProcess
):
    """A crashed server process must not pass readiness via another listener."""
    with crashing_server:
        assert crashing_server._server_process.wait(timeout=10) == 1
        with _serving(health_server), pytest.raises(RuntimeError, match="code 1"):
            crashing_server.wait_until_ready(timeout=10, request_timeout=1.0)
