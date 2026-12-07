"""Stdlib-only client for querying an OpenAI-compatible Dual-T4 LLM server."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator


class LLMClientError(RuntimeError):
    """Raised when the remote LLM server returns an error or cannot be reached."""


def load_dotenv(env_path: str | Path = ".env") -> dict[str, str]:
    """Load key=value pairs from a .env file into os.environ without overwriting existing keys."""
    loaded: dict[str, str] = {}
    path = Path(env_path)
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


def normalize_base_url(url: str) -> str:
    """Normalize a server URL so it ends with '/v1' without trailing slashes."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise LLMClientError("Server URL is empty. Pass --url or set LLM_BASE_URL.")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


class RemoteLLMClient:
    """Lightweight OpenAI-compatible HTTP client using only Python's standard library."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "",
        timeout: float = 180.0,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout = timeout

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "dual-t4-hf-llm-client/0.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update(extra)
        return headers

    def _open(self, url: str, data: bytes | None = None, headers: dict[str, str] | None = None):
        req = urllib.request.Request(url, data=data, headers=headers or self._headers())
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()
            hint = ""
            if exc.code == 401:
                hint = " Check that --api-key / LLM_API_KEY matches the notebook API_KEY."
            elif exc.code in (502, 503, 530):
                hint = " The notebook server or Cloudflare tunnel may have stopped."
            raise LLMClientError(f"HTTP {exc.code} from {url}: {body or exc.reason}.{hint}") from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(
                f"Could not connect to {url}: {exc.reason}. "
                "Verify the tunnel URL and that the notebook is still running."
            ) from exc

    def health(self) -> dict[str, Any]:
        """Query the root /health endpoint."""
        root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        with self._open(f"{root_url}/health") as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return {"status": "ok"}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"status": raw}

    def list_models(self) -> list[str]:
        """Return model IDs reported by GET /v1/models."""
        with self._open(f"{self.base_url}/models") as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [item["id"] for item in payload.get("data", []) if "id" in item]

    def resolve_model(self) -> str:
        """Return the configured model or auto-detect the active model from /v1/models."""
        if self.model:
            return self.model
        models = self.list_models()
        if not models:
            raise LLMClientError("No models returned by /v1/models; pass --model explicitly.")
        self.model = models[0]
        return self.model

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Send a non-streaming chat completion request and return the assistant reply."""
        target_model = model or self.resolve_model()
        body = json.dumps(
            {
                "model": target_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
        ).encode("utf-8")
        headers = self._headers({"Content-Type": "application/json"})
        with self._open(f"{self.base_url}/chat/completions", data=body, headers=headers) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Unexpected response payload: {payload}") from exc

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """Send a streaming chat completion request and yield text chunks."""
        target_model = model or self.resolve_model()
        body = json.dumps(
            {
                "model": target_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
        ).encode("utf-8")
        headers = self._headers({"Content-Type": "application/json", "Accept": "text/event-stream"})
        with self._open(f"{self.base_url}/chat/completions", data=body, headers=headers) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content
