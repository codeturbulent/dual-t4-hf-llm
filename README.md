# Dual NVIDIA T4 (32GB) Hugging Face LLM Server & PC Client

Run Hugging Face Large Language Models across **2x NVIDIA T4 GPUs (16GB x 2 = 32GB total VRAM)** inside a Jupyter Notebook (such as **Kaggle GPU T4 x2** or any dual-T4 cloud Jupyter environment), expose an **OpenAI-compatible API** over a free **Cloudflare Quick Tunnel**, and query the model directly from your **local PC**.

---

## Project Structure

```text
dual-t4-hf-llm/
├── notebooks/
│   ├── dual_t4_llm_final.ipynb                # All-in-one: vLLM + Transformers fallback + Serveo/Cloudflare
│   ├── 01_vllm_dual_t4_server.ipynb           # Dedicated vLLM tensor-parallel server (2x T4)
│   └── 02_transformers_fallback_server.ipynb  # Dedicated Transformers + Accelerate + 4-bit FastAPI
├── client/
│   ├── llm_client.py                          # Zero-dependency OpenAI-compatible Python client
│   ├── chat.py                                # Interactive & one-shot CLI for your local PC
│   ├── local_proxy.py                         # Local HTTP bridge (127.0.0.1:8081) for OpenCode/Bun
│   └── openai_sdk_example.py                  # Optional example using the official `openai` package
├── tests/
│   └── test_client.py                         # Unit tests using a local mock server
├── .env.example                               # Template for your local PC connection settings
├── pyproject.toml
└── requirements-client.txt
```

---

## Part 1: Run the Model on Your 2x NVIDIA T4 Jupyter Notebook

### 1. Pick the Right Notebook
- **All-in-One Final Notebook (Recommended):** [`notebooks/dual_t4_llm_final.ipynb`](notebooks/dual_t4_llm_final.ipynb)  
  Combines **vLLM** (`tensor_parallel_size=2`, `dtype=half`, OpenCode tool-calling, `MAX_MODEL_LEN=8192`), automatic **Transformers 4-bit fallback**, Kaggle disk/Xet safeguards, and **Serveo** tunnel (plus optional Cloudflare Named Tunnel / Pinggy).
- **Dedicated vLLM:** [`notebooks/01_vllm_dual_t4_server.ipynb`](notebooks/01_vllm_dual_t4_server.ipynb)
- **Dedicated Transformers Fallback:** [`notebooks/02_transformers_fallback_server.ipynb`](notebooks/02_transformers_fallback_server.ipynb)

### 2. Upload & Configure the Notebook
1. Upload `notebooks/01_vllm_dual_t4_server.ipynb` to **Kaggle** (or your dual-T4 JupyterLab server).
2. On Kaggle, open **Settings -> Accelerator -> GPU T4 x2** and enable **Internet** (needed to download Hugging Face weights and `cloudflared`).
3. Run **Cell 1** to confirm 2x T4 GPUs (~32 GB total VRAM) are detected.
4. Run **Cell 2** to install `vllm`, `huggingface_hub`, `openai`, and download `cloudflared`.
5. Edit **Cell 3** to choose your Hugging Face model:

| Model ID | Format | Approx. VRAM | `QUANTIZATION` | Notes |
|---|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | FP16 | ~14.5 GB | `None` | Fast default, huge context window, no HF token needed |
| `Qwen/Qwen2.5-14B-Instruct-AWQ` | 4-bit AWQ | ~8.5 GB | `"awq"` | Great reasoning & speed balance |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | 4-bit AWQ | ~18 GB | `"awq"` | Largest Qwen2.5 that fits comfortably in 32GB (2x T4) |
| `meta-llama/Llama-3.1-8B-Instruct` | FP16 | ~16 GB | `None` | Requires `HF_TOKEN` + Meta license acceptance |

> **Gated Models (Llama, Gemma, etc.):** Add your Hugging Face token as a Kaggle Secret named `HF_TOKEN`, or paste it into `HF_TOKEN` in Cell 3.

### 3. Start the Server & Tunnel
6. Run **Cell 4** (optional HF login).
7. Run **Cell 5** to launch `vllm` across both T4 GPUs and wait until it prints:
   `vLLM server is READY at http://127.0.0.1:8000/v1`
8. Run **Cell 6** to launch the Cloudflare Quick Tunnel. It will print something like:

```text
======================================================================
COPY THESE TO YOUR LOCAL PC (.env or CLI flags):
LLM_BASE_URL=https://random-words-here.trycloudflare.com/v1
LLM_API_KEY=sk-t4-xxxxxxxxxxxxxxxxxxxxxx
======================================================================
```

Keep the notebook session alive while you query it from your PC.

---

## Part 2: Ask the Model from Your Local PC

`client/chat.py` uses **only Python's standard library** (Python 3.10+), so it runs immediately on your PC without needing `pip install`.

### Option A: Save Credentials in `.env` (Easiest)

1. Clone this repository on your PC:
   ```bash
   git clone https://github.com/codeturbulent/dual-t4-hf-llm.git
   cd dual-t4-hf-llm
   ```
2. Create `.env` from the example and paste the two lines printed by Notebook Cell 6:
   ```bash
   cp .env.example .env
   # Edit .env with your LLM_BASE_URL and LLM_API_KEY
   ```
3. Verify the connection from your PC:
   ```bash
   python3 client/chat.py --check
   ```
4. Ask a one-shot question:
   ```bash
   python3 client/chat.py "Explain gradient accumulation in simple terms."
   ```
5. Start an interactive streaming chat session:
   ```bash
   python3 client/chat.py
   ```
   Inside interactive mode: `/clear` resets history, `/model` shows the loaded model, `/exit` quits.

### Option B: Pass Flags Directly (No `.env` Needed)

```bash
python3 client/chat.py \
  --url "https://random-words-here.trycloudflare.com/v1" \
  --api-key "sk-t4-xxxxxxxxxxxxxxxxxxxxxx" \
  "Write a Python function to merge two sorted lists."
```

### Option C: Use the Official `openai` Python SDK (or Any OpenAI-Compatible App)

Because the notebook serves a standard OpenAI-compatible API, you can also point `openai`, Open WebUI, Continue, LangChain, or `curl` at `LLM_BASE_URL`:

```bash
# Optional: create a local venv with uv or pip if you want to run client/openai_sdk_example.py
uv venv && uv pip install -r requirements-client.txt
uv run python client/openai_sdk_example.py
```

Or test directly with `curl`:

```bash
curl -s "https://random-words-here.trycloudflare.com/v1/chat/completions" \
  -H "Authorization: Bearer sk-t4-xxxxxxxxxxxxxxxxxxxxxx" \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Option D: Use with OpenCode (Local HTTP Bridge)

If OpenCode (Bun) hits `EPROTO` TLS errors directly against a tunnel URL, run the included stdlib local HTTP proxy:

```bash
python3 client/local_proxy.py --port 8081
```

Then point OpenCode's `baseURL` in `~/.config/opencode/opencode.json` to `http://127.0.0.1:8081/v1`.

---

## Running Local Tests

Verify the PC client against a built-in mock OpenAI-compatible server:

```bash
python3 -m unittest discover -s tests -v
```

---

## Troubleshooting

- **Only 1 GPU detected (`CUDA GPUs: 1`)**: On Kaggle, switch **Settings -> Accelerator** to **GPU T4 x2**.
- **`bfloat16` not supported error**: NVIDIA T4 (`sm_75`) only supports `float16` (`DTYPE = "half"`). Never change `DTYPE` to `bfloat16`.
- **Out of Memory (OOM) on larger models**: Lower `MAX_MODEL_LEN` (e.g., `2048`) or use an AWQ 4-bit model (`QUANTIZATION = "awq"`).
- **HTTP 502 / 530 or Connection Error from PC**: Your notebook session timed out, Cell 5/6 stopped, or the quick tunnel closed. Re-run Cell 5 & Cell 6 to get a fresh `trycloudflare.com` URL.
- **Note on Quick Tunnel URLs**: Each time you restart Cell 6, Cloudflare assigns a new `*.trycloudflare.com` URL — update `.env` (or `--url`) on your PC whenever you restart the tunnel.
