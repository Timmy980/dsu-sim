"""
Updated target application — HTTP server v2.0.

Drop-in replacement for systems/baseline/app.py launched after a DSU update.
Differences from v1.0:
  - Reports version "2.0" in every response.
  - Adds a small simulated processing cost (0.5 ms) representing new logic
    introduced by the update — makes the two versions distinguishable in
    response-latency measurements.

Start with:  python systems/updated/app.py
"""
import http.server
import json
import socketserver
import time

PORT = 8080
VERSION = "2.0"
_PROCESSING_S = 0.0005   # 0.5 ms simulated processing overhead


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self._respond(200)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        time.sleep(_PROCESSING_S)   # simulate updated business logic
        self._respond(200)

    def _respond(self, code: int) -> None:
        body = json.dumps({"version": VERSION, "status": "ok"}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    server = _Server(("", PORT), Handler)
    print(f"updated v{VERSION} ready on port {PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
