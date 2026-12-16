"""One OpenAI-compatible endpoint in front of several vLLM servers (one per GPU).

    python3 cloud/router.py --port 9000 --backend http://127.0.0.1:8100 --backend http://127.0.0.1:8101 ...

- **By model.** Each backend is asked every few seconds which model it serves
  (``/v1/models``) and whether it is healthy (``/health``), so backends can
  come and go: the aux GPU serving bf16 and then int4 is picked up when it
  starts. A request goes to a healthy backend serving its ``model``.
- **Sticky.** Requests carrying the same ``X-Session-Id`` (one AgentAudit
  analysis = one episode) stay on one backend, so its prefix cache holds the
  episode's shared prompt prefixes. A new session goes to the backend with
  the fewest requests in flight; a session whose backend went away moves, and
  so does one whose backend has REBALANCE_GAP more requests in flight than the
  least busy one (a replica that joins late, such as the aux GPU after its
  arms, would otherwise get only sessions that start after it joined).
- ``GET /v1/models`` lists every model served; ``GET /health`` is 200 when
  at least one backend is healthy; ``GET /router`` shows the backends and load.

Standard library only (ThreadingHTTPServer + http.client): every request
holds one thread for as long as the model takes, which is fine for a few
hundred in flight. Non-streaming requests only, as AgentAudit makes them.
"""
from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 64 * 1024 * 1024
SESSIONS_KEPT = 20000
REBALANCE_GAP = 16


class Backend:
    def __init__(self, url: str):
        parts = urlsplit(url)
        self.url, self.host, self.port = url, parts.hostname, parts.port or 80
        self.models: set[str] = set()
        self.healthy = False
        self.in_flight = 0
        self.sessions = 0
        self.served = 0

    def get(self, path: str, timeout: float = 5):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def refresh(self) -> None:
        try:
            status, _ = self.get("/health")
            healthy = status == 200
            models = set()
            if healthy:
                status, body = self.get("/v1/models")
                models = {item["id"] for item in json.loads(body)["data"]} if status == 200 else set()
            self.healthy, self.models = healthy and bool(models), models
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            self.healthy, self.models = False, set()


class Router:
    def __init__(self, urls: list[str], poll: float = 5):
        self.backends = [Backend(url) for url in urls]
        self.sessions: OrderedDict[str, Backend] = OrderedDict()
        self.lock = threading.Lock()
        self.poll = poll
        for backend in self.backends:
            backend.refresh()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while True:
            time.sleep(self.poll)
            for backend in self.backends:
                backend.refresh()

    def choose(self, model: str, session: str | None) -> Backend | None:
        with self.lock:
            serving = [backend for backend in self.backends if backend.healthy and model in backend.models]
            if not serving:
                return None
            idlest = min(serving, key=lambda backend: (backend.in_flight, backend.sessions))
            if session and session in self.sessions:
                chosen = self.sessions[session]
                if chosen in serving and chosen.in_flight < idlest.in_flight + REBALANCE_GAP:
                    self.sessions.move_to_end(session)
                    chosen.in_flight += 1
                    return chosen
                chosen.sessions -= 1
                del self.sessions[session]
            chosen = idlest
            chosen.in_flight += 1
            if session:
                self.sessions[session] = chosen
                chosen.sessions += 1
                while len(self.sessions) > SESSIONS_KEPT:
                    _, dropped = self.sessions.popitem(last=False)
                    dropped.sessions -= 1
            return chosen

    def release(self, backend: Backend) -> None:
        with self.lock:
            backend.in_flight -= 1
            backend.served += 1

    def status(self) -> dict:
        with self.lock:
            return {"backends": [{"url": b.url, "healthy": b.healthy, "models": sorted(b.models),
                                  "in_flight": b.in_flight, "sessions": b.sessions, "served": b.served}
                                 for b in self.backends], "sessions": len(self.sessions)}


def handler_for(router: Router, timeout: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _reply(self, status: int, body: bytes, content_type: str = "application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                ok = any(backend.healthy for backend in router.backends)
                return self._reply(200 if ok else 503, b"{}")
            if self.path == "/v1/models":
                models = sorted({model for backend in router.backends if backend.healthy
                                 for model in backend.models})
                return self._reply(200, json.dumps({"object": "list", "data": [
                    {"id": model, "object": "model"} for model in models]}).encode())
            if self.path == "/router":
                return self._reply(200, json.dumps(router.status(), indent=2).encode())
            if self.path in ("/metrics", "/version"):
                # The first healthy backend's, for provenance; /metrics of each backend is on its own port.
                backend = next((b for b in router.backends if b.healthy), None)
                if backend:
                    status, body = backend.get(self.path)
                    return self._reply(status, body, "text/plain")
            return self._reply(404, b'{"error": "not found"}')

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                return self._reply(413, b'{"error": "body missing or too large"}')
            body = self.rfile.read(length)
            try:
                model = json.loads(body).get("model")
            except ValueError:
                return self._reply(400, b'{"error": "body is not JSON"}')
            backend = router.choose(model, self.headers.get("X-Session-Id"))
            if backend is None:
                # Transient for the client (it retries after a pause): the server may be starting.
                return self._reply(503, json.dumps({"error": f"no healthy backend serves {model!r}"}).encode())
            try:
                connection = http.client.HTTPConnection(backend.host, backend.port, timeout=timeout)
                try:
                    connection.request("POST", self.path, body=body, headers={
                        "Content-Type": "application/json", "Content-Length": str(len(body))})
                    response = connection.getresponse()
                    data = response.read()
                    status, content_type = response.status, response.getheader("Content-Type", "application/json")
                finally:
                    connection.close()
            except (OSError, http.client.HTTPException) as error:
                status, data, content_type = 502, json.dumps({"error": f"backend failed: {error}"}).encode(), \
                    "application/json"
            finally:
                router.release(backend)
            try:
                self._reply(status, data, content_type)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--backend", action="append", required=True, help="a vLLM server's base URL (repeat)")
    parser.add_argument("--timeout", type=float, default=7200, help="seconds a backend may take to answer")
    args = parser.parse_args(argv)
    router = Router(args.backend)
    server = ThreadingHTTPServer((args.host, args.port), handler_for(router, args.timeout))
    server.daemon_threads = True
    server.request_queue_size = 1024
    print(f"router on {args.host}:{args.port} -> {', '.join(args.backend)}", file=sys.stderr, flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
