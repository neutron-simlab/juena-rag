"""An OpenAI-compatible embedding server on a loopback port. Test scaffolding.

Answers with :class:`fakes.FakeEmbedder`'s vectors, so what it embeds matches what
the test corpus was ingested with. It can also misbehave the ways a real one does:
send its answer in pieces, each soon enough after the last to satisfy a client's
read timeout, refuse, or redirect.
"""

import json
import queue
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fakes import FakeEmbedder

DIMENSION = 8


class EmbeddingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        #: Each question asked, in order, however it was answered.
        self.asked: list[str] = []
        #: Seconds between the pieces of an answer; 0 sends it at once.
        self.drip = 0.0
        #: How many of the next requests to refuse with 503.
        self.refuse = 0
        #: Where to redirect to instead of answering, after ``drip`` seconds.
        self.redirect: str | None = None
        #: Set when a client closed the connection before its answer was complete.
        self.hung_up = threading.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


class _Handler(BaseHTTPRequestHandler):
    server: EmbeddingServer  # pyright: ignore[reportIncompatibleVariableOverride]
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        texts = json.loads(self.rfile.read(size))["input"]
        self.server.asked.extend(texts)
        if self.server.redirect:
            time.sleep(self.server.drip)
            self.send_response(307)
            self.send_header("Location", f"{self.server.redirect}/embeddings")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        status = 200
        if self.server.refuse:
            self.server.refuse -= 1
            status = 503
        embedder = FakeEmbedder(dimension=DIMENSION)
        body = json.dumps(
            {
                "object": "list",
                "model": "fake-embedder",
                "data": [
                    {"object": "embedding", "index": i, "embedding": vector}
                    for i, vector in enumerate(embedder.embed_documents(texts))
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        pieces = 20 if self.server.drip else 1
        step = -(-len(body) // pieces)
        try:
            for start in range(0, len(body), step):
                time.sleep(self.server.drip)
                self.wfile.write(body[start : start + step])
        except OSError:
            self.server.hung_up.set()
            self.close_connection = True


@contextmanager
def embedding_server():
    """Run one on a free port for the length of the ``with``."""
    server = EmbeddingServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@contextmanager
def silent_tls_server():
    """Accept one connection and never answer its TLS handshake.

    Yields its URL and a queue, which gets how many seconds the client kept the
    connection open, once it has closed it.
    """
    open_for: queue.Queue[float] = queue.Queue()
    listener = socket.create_server(("127.0.0.1", 0))

    def accept():
        connection, _ = listener.accept()
        accepted = time.monotonic()
        with connection:
            connection.settimeout(10)
            try:
                while connection.recv(65536):
                    pass
            except TimeoutError:
                return
            open_for.put(time.monotonic() - accepted)

    threading.Thread(target=accept, daemon=True).start()
    with listener:
        yield f"https://127.0.0.1:{listener.getsockname()[1]}/v1", open_for
