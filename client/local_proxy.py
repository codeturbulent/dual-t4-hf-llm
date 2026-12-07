#!/usr/bin/env python3
"""Local HTTP-to-HTTPS OpenAI-compatible bridge for OpenCode / Bun clients.

Forwards plain HTTP requests on 127.0.0.1:8081 to the remote notebook tunnel URL
over Python's TLS stack, avoiding Bun HTTP/2 EPROTO issues on Serveo tunnels.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client.llm_client import load_dotenv, normalize_base_url

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


class ProxyConfig:
    def __init__(self, target_base_url: str, api_key: str, timeout: float = 300.0) -> None:
        normalized = normalize_base_url(target_base_url)
        # Strip trailing /v1 so caller paths like /v1/models or /v1/chat/completions map 1:1
        root_url = normalized[:-3] if normalized.endswith("/v1") else normalized
        parts = urlsplit(root_url)
        self.scheme = parts.scheme
        self.host = parts.hostname or ""
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.base_path = parts.path.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.ssl_ctx = ssl.create_default_context() if self.scheme == "https" else None


def make_handler(config: ProxyConfig) -> type[BaseHTTPRequestHandler]:
    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            sys.stderr.write(f"[proxy] {self.address_string()} - {format % args}\n")

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None

            req_headers: dict[str, str] = {}
            for key, val in self.headers.items():
                if key.lower() not in HOP_BY_HOP_HEADERS:
                    req_headers[key] = val
            req_headers.setdefault("User-Agent", "dual-t4-hf-llm-proxy/0.1")
            if config.api_key and "authorization" not in {k.lower() for k in req_headers}:
                req_headers["Authorization"] = f"Bearer {config.api_key}"
            if body is not None:
                req_headers["Content-Length"] = str(len(body))

            target_path = f"{config.base_path}{self.path}"
            conn: http.client.HTTPConnection
            if config.scheme == "https":
                conn = http.client.HTTPSConnection(
                    config.host, config.port, timeout=config.timeout, context=config.ssl_ctx
                )
            else:
                conn = http.client.HTTPConnection(config.host, config.port, timeout=config.timeout)

            headers_sent = False
            try:
                conn.request(self.command, target_path, body=body, headers=req_headers)
                resp = conn.getresponse()

                self.send_response(resp.status, resp.reason)
                content_type = resp.getheader("Content-Type", "")
                is_stream = "text/event-stream" in content_type.lower()
                upstream_len = resp.getheader("Content-Length")

                for key, val in resp.getheaders():
                    if key.lower() in HOP_BY_HOP_HEADERS:
                        continue
                    self.send_header(key, val)

                if is_stream or upstream_len is None:
                    self.send_header("Transfer-Encoding", "chunked")
                    headers_sent = True
                    self.end_headers()
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    payload = resp.read()
                    self.send_header("Content-Length", str(len(payload)))
                    headers_sent = True
                    self.end_headers()
                    if payload:
                        self.wfile.write(payload)
                        self.wfile.flush()
            except Exception as exc:
                sys.stderr.write(f"[proxy ERROR] {self.command} {self.path}: {exc!r}\n")
                self.close_connection = True
                if not headers_sent:
                    err_body = json.dumps({"error": {"message": f"Proxy error: {exc}"}}).encode("utf-8")
                    try:
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_body)))
                        self.end_headers()
                        self.wfile.write(err_body)
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                conn.close()

        def do_GET(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            self._forward()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

    return BridgeHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local HTTP proxy for OpenCode -> Dual-T4 tunnel.")
    parser.add_argument("--host", default="127.0.0.1", help="Local bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8081, help="Local bind port (default: 8081)")
    parser.add_argument("--url", help="Remote tunnel URL (overrides LLM_BASE_URL)")
    parser.add_argument("--api-key", help="Bearer API key (overrides LLM_API_KEY)")
    parser.add_argument("--env-file", default=str(PROJECT_ROOT / ".env"), help="Path to .env file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env_file)
    target_url = args.url or os.environ.get("LLM_BASE_URL", "")
    api_key = args.api_key or os.environ.get("LLM_API_KEY", "")

    config = ProxyConfig(target_url, api_key)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(config))
    print(
        f"Local proxy listening on http://{args.host}:{args.port}/v1 -> {config.scheme}://{config.host}:{config.port}{config.base_path}/v1",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping proxy.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
