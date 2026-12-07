"""Example using the official `openai` Python SDK with your Dual-T4 notebook server."""

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai import OpenAI
from client.llm_client import load_dotenv, normalize_base_url

load_dotenv(".env")

client = OpenAI(
    base_url=normalize_base_url(os.environ["LLM_BASE_URL"]),
    api_key=os.environ["LLM_API_KEY"],
)

model_id = os.environ.get("LLM_MODEL") or client.models.list().data[0].id
print(f"Using model: {model_id}\n")

stream = client.chat.completions.create(
    model=model_id,
    messages=[
        {"role": "system", "content": "You are a concise, helpful assistant."},
        {"role": "user", "content": "Give me 3 tips for getting the best speed on 2x NVIDIA T4 GPUs."},
    ],
    temperature=0.7,
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
