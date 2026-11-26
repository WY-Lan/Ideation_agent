import hmac
import secrets
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit

import httpx


@contextmanager
def anthropic_gateway(base_url: str, key: str):
    """Connect Claude Code's local Anthropic requests to the configured HTTPS gateway."""
    local_key = secrets.token_urlsafe(32)
    with httpx.Client(timeout=httpx.Timeout(150, connect=12), follow_redirects=False) as client:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                path = urlsplit(self.path)
                if path.path not in {"/v1/messages", "/v1/messages/count_tokens"}:
                    self.send_error(404)
                    return
                supplied = self.headers.get("x-api-key", "")
                if not supplied:
                    supplied = self.headers.get("authorization", "").removeprefix("Bearer ")
                if not hmac.compare_digest(supplied, local_key):
                    self.send_error(401)
                    return
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self.send_error(411)
                    return
                if not 0 < length <= 10_000_000:
                    self.send_error(413)
                    return

                headers = {
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                betas = self.headers.get("anthropic-beta")
                if betas:
                    headers["anthropic-beta"] = betas
                endpoint = base_url + path.path
                if path.query:
                    endpoint += "?" + path.query
                self.connection.settimeout(160)
                body = self.rfile.read(length)
                responded = False
                try:
                    with client.stream("POST", endpoint, headers=headers, content=body) as response:
                        self.send_response(response.status_code)
                        self.send_header("content-type", response.headers.get("content-type", "application/json"))
                        if request_id := response.headers.get("request-id"):
                            self.send_header("request-id", request_id)
                        if retry_after := response.headers.get("retry-after"):
                            self.send_header("retry-after", retry_after)
                        self.send_header("connection", "close")
                        self.end_headers()
                        responded = True
                        for chunk in response.iter_bytes():
                            self.wfile.write(chunk)
                            self.wfile.flush()
                except httpx.HTTPError:
                    if not responded:
                        body = b'{"type":"error","error":{"type":"api_error","message":"AIHubMix connection failed"}}'
                        self.send_response(502)
                        self.send_header("content-type", "application/json")
                        self.send_header("content-length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                except OSError:
                    pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}", local_key
            finally:
                server.shutdown()
                thread.join()
