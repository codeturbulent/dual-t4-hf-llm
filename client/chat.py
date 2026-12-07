#!/usr/bin/env python3
"""Interactive and one-shot CLI to query your remote Dual-T4 notebook LLM from this PC."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running directly as `python3 client/chat.py` without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client.llm_client import LLMClientError, RemoteLLMClient, load_dotenv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query a Hugging Face LLM running in your Dual-T4 Jupyter notebook."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt. Omit to start interactive chat mode.",
    )
    parser.add_argument("--url", help="Notebook tunnel URL (overrides LLM_BASE_URL)")
    parser.add_argument("--api-key", help="Bearer API key (overrides LLM_API_KEY)")
    parser.add_argument("--model", help="Model ID (defaults to active model on server)")
    parser.add_argument("--system", default="", help="Optional system prompt")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max tokens to generate")
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming")
    parser.add_argument("--check", action="store_true", help="Check connection and list models")
    parser.add_argument("--env-file", default=".env", help="Path to .env file (default: .env)")
    return parser.parse_args(argv)


def ask_once(
    client: RemoteLLMClient,
    messages: list[dict[str, str]],
    *,
    stream: bool,
    temperature: float,
    max_tokens: int,
) -> str:
    if not stream:
        reply = client.chat(messages, temperature=temperature, max_tokens=max_tokens)
        print(reply, flush=True)
        return reply

    chunks: list[str] = []
    for chunk in client.stream_chat(messages, temperature=temperature, max_tokens=max_tokens):
        print(chunk, end="", flush=True)
        chunks.append(chunk)
    print(flush=True)
    return "".join(chunks)


def run_interactive(
    client: RemoteLLMClient,
    *,
    system_prompt: str,
    stream: bool,
    temperature: float,
    max_tokens: int,
) -> int:
    model_name = client.resolve_model()
    print(f"Connected to {client.base_url} | Model: {model_name}")
    print("Commands: /clear (reset history), /model (show model), /exit (quit)\n")

    history: list[dict[str, str]] = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0

        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            print("Bye!")
            return 0
        if user_text == "/clear":
            history = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("[History cleared]\n")
            continue
        if user_text == "/model":
            print(f"[Active model: {client.resolve_model()}]\n")
            continue

        history.append({"role": "user", "content": user_text})
        print("Assistant> ", end="", flush=True)
        try:
            reply = ask_once(
                client,
                history,
                stream=stream,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            history.append({"role": "assistant", "content": reply})
            print()
        except LLMClientError as exc:
            history.pop()
            print(f"\n[Error] {exc}\n", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.env_file)

    base_url = args.url or os.environ.get("LLM_BASE_URL", "")
    api_key = args.api_key or os.environ.get("LLM_API_KEY", "")
    model = args.model or os.environ.get("LLM_MODEL", "")

    try:
        client = RemoteLLMClient(base_url=base_url, api_key=api_key, model=model)
        if args.check:
            models = client.list_models()
            print(f"OK! Connected to {client.base_url}")
            print("Available models:", ", ".join(models) if models else "(none)")
            return 0

        if args.prompt:
            messages: list[dict[str, str]] = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            messages.append({"role": "user", "content": " ".join(args.prompt)})
            ask_once(
                client,
                messages,
                stream=not args.no_stream,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            return 0

        return run_interactive(
            client,
            system_prompt=args.system,
            stream=not args.no_stream,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    except LLMClientError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
