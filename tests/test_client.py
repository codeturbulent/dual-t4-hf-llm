"""Unit tests for the local PC LLM client using a local mock OpenAI-compatible server."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from client.chat import main as chat_main
from client.llm_client import LLMClientError, RemoteLLMClient, load_dotenv, normalize_base_url
from client.local_proxy import ProxyConfig, make_handler

EXPECTED_KEY = "sk-test-secret"
MOCK_MODEL = "Qwen/Qwen2.5-7B-Instruct"


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Silence server logs during test output

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {EXPECTED_KEY}"

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": MOCK_MODEL, "object": "model"}]})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = req["messages"][-1]["content"]

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in ["Hello ", "from ", f"T4: {user_msg}"]:
                event = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self._send_json(
            200,
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": req.get("model", MOCK_MODEL),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Echo: {user_msg}"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )


class RemoteLLMClientTests(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_normalize_base_url(self) -> None:
        self.assertEqual(normalize_base_url("https://abc.trycloudflare.com"), "https://abc.trycloudflare.com/v1")
        self.assertEqual(normalize_base_url("https://abc.trycloudflare.com/"), "https://abc.trycloudflare.com/v1")
        self.assertEqual(normalize_base_url("https://abc.trycloudflare.com/v1/"), "https://abc.trycloudflare.com/v1")
        with self.assertRaises(LLMClientError):
            normalize_base_url("   ")

    def test_health_and_models(self) -> None:
        client = RemoteLLMClient(self.base_url, api_key=EXPECTED_KEY)
        self.assertEqual(client.health(), {"status": "ok"})
        self.assertEqual(client.list_models(), [MOCK_MODEL])
        self.assertEqual(client.resolve_model(), MOCK_MODEL)

    def test_non_streaming_chat(self) -> None:
        client = RemoteLLMClient(f"{self.base_url}/v1", api_key=EXPECTED_KEY)
        reply = client.chat([{"role": "user", "content": "ping"}])
        self.assertEqual(reply, "Echo: ping")

    def test_streaming_chat(self) -> None:
        client = RemoteLLMClient(self.base_url, api_key=EXPECTED_KEY)
        chunks = list(client.stream_chat([{"role": "user", "content": "ping"}]))
        self.assertEqual("".join(chunks), "Hello from T4: ping")

    def test_invalid_api_key_raises_helpful_error(self) -> None:
        client = RemoteLLMClient(self.base_url, api_key="wrong-key")
        with self.assertRaises(LLMClientError) as ctx:
            client.list_models()
        self.assertIn("401", str(ctx.exception))

    def test_load_dotenv_and_cli_one_shot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                f'LLM_BASE_URL="{self.base_url}"\nLLM_API_KEY={EXPECTED_KEY}\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                loaded = load_dotenv(env_file)
                self.assertEqual(loaded["LLM_API_KEY"], EXPECTED_KEY)

                stdout = StringIO()
                with patch("sys.stdout", stdout):
                    exit_code = chat_main(["--env-file", str(env_file), "--no-stream", "test-prompt"])
                self.assertEqual(exit_code, 0)
                self.assertEqual(stdout.getvalue().strip(), "Echo: test-prompt")

                stdout_check = StringIO()
                with patch("sys.stdout", stdout_check):
                    check_code = chat_main(["--env-file", str(env_file), "--check"])
                self.assertEqual(check_code, 0)
                self.assertIn(MOCK_MODEL, stdout_check.getvalue())

    def test_local_proxy_forwards_non_streaming_and_streaming(self) -> None:
        cfg = ProxyConfig(self.base_url, EXPECTED_KEY)
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg))
        proxy_port = proxy.server_address[1]
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()
        try:
            client = RemoteLLMClient(f"http://127.0.0.1:{proxy_port}/v1", api_key="")
            self.assertEqual(client.list_models(), [MOCK_MODEL])
            self.assertEqual(client.chat([{"role": "user", "content": "via-proxy"}]), "Echo: via-proxy")
            chunks = list(client.stream_chat([{"role": "user", "content": "stream-proxy"}]))
            self.assertEqual("".join(chunks), "Hello from T4: stream-proxy")
        finally:
            proxy.shutdown()
            proxy.server_close()


if __name__ == "__main__":
    unittest.main()
