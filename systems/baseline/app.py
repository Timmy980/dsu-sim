"""
Baseline target application — HTTP server v1.0.

Listens on port 8080.  Handles:
  GET  /        health check (used by launcher readiness poll)
  POST /        workload endpoint (used by HttpGenerator)

Start with:  python systems/baseline/app.py
"""
import http.server
import json
import socketserver

PORT = 8080
VERSION = "1.0"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self._respond(200)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self._respond(200)

    def _respond(self, code: int) -> None:
        body = json.dumps({"version": VERSION, "status": "ok"}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass  # suppress per-request noise


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    server = _Server(("", PORT), Handler)
    print(f"baseline v{VERSION} ready on port {PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
