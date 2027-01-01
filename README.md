# NyaySahayak AI — Indian Consumer Rights Chatbot

Full-stack local and cloud-deployed AI assistant grounded in the **Consumer Protection Act, 2019**, CCPA guidelines, RBI/IRDAI/TRAI/DGCA/FSSAI rules, the National Consumer Helpline (**1915**), and the **e-Jagriti** portal.

- **Live Hugging Face Space (ZeroGPU):** [`30souravleo/NyaySahayak_AI`](https://huggingface.co/spaces/30souravleo/NyaySahayak_AI) (`https://30souravleo-nyaysahayak-ai.hf.space`)
- **GGUF Model Repository:** [`30souravleo/gemma4-e2b-consumer-q4_k_m.gguf`](https://huggingface.co/30souravleo/gemma4-e2b-consumer-q4_k_m.gguf)

Runs **100% locally in-process** (no Ollama, no external LLM host, no API keys required).

---

## Key Features

- **In-Process Quantized LLM (`llama-cpp-python`):** Loads Gemma `.gguf` models directly inside the Python process with startup preloading, Flash Attention (`flash_attn=True`), and strict role-alternation sanitization.
- **Persistent Vector RAG (ChromaDB):** Semantic search over 200 curated Indian consumer rights Q&A records persisted in `data/chroma_db/`, with configurable similarity thresholds (`RAG_MIN_SCORE` and `RAG_FOLLOWUP_MIN_SCORE`) enforced directly inside retrieval.
- **Topic-Matched Dynamic Follow-Up Pills:** After every answer, the 4 oval prompt buttons update with verified, category-matched follow-up questions covering all 13 in-scope categories (zero extra LLM latency).
- **Instant Fast-Path Gates (No RAG / LLM Delay):**
  - **Greetings:** `hi`, `hey`, `heey`, `hlo`, `hello`, `namaste`, `namaskar`, `pranam`, `good morning/afternoon/evening/day` (with optional `"there"`).
  - **Identity:** `"what is your name?"`, `"who are you?"` → responds instantly as **NyaySahayak**.
  - **Goodbyes:** `bye`, `good bye`, `goodbye`, `see you later`, `see you soon`, `take care`, `cya`, `tata`, `alvida`.
- **Split-Screen Interactive UI (Local FastAPI):**
  - Collapsible/expandable 5-slide **Consumer Rights Guide** beside the chat.
  - **Light / Dark Blue mode** toggle (Sun/Moon icon) saved in `localStorage`.
  - **Chat background color picker** (7 themes with auto-adjusted readable text contrast).
  - Personalized greeting using the logged-in user's name.
  - Full-reply rendering with a circling blue sparkling **"Generating..."** loader and a **Stop** button (`AbortController`).
- **Dual Chat Endpoints:** Full-response (`POST /api/chat`) and **SSE token streaming** (`POST /api/chat/stream`).
- **Authentication & External Excel Logging:** PBKDF2-SHA256 hashed passwords stored in `data/auth_store.json`, with every new signup automatically appended to `data/users.xlsx`.
- **Real-Time Terminal & File Logging:** Step-by-step latency, token counts (`prompt=`, `out=`, `tok/s`), and thinking-tag status printed **only in the terminal** and saved to `logs/chat_pipeline.log` / `logs/chat_pipeline.jsonl`.
- **Cloud Deployment Ready:** Includes `hf_app.py` for **Hugging Face Spaces (Gradio + ZeroGPU)** plus `Dockerfile` / `.dockerignore` for self-hosted Docker environments.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User Browser] -->|FastAPI Local / HF Gradio Space| API[Backend]
    API --> G{Fast-Path?<br/>Greeting / Identity / Bye}
    G -->|Yes| GR[Instant Reply]
    G -->|No| RW[Safe Follow-Up Query Rewriter]
    RW --> DB[(ChromaDB + all-MiniLM-L6-v2)]
    DB -->|Score >= RAG_MIN_SCORE| LLM[Gemma GGUF via llama-cpp-python]
    DB -->|Category Follow-Ups| FU[4 Topic-Matched Chips]
    LLM --> API
    FU --> API
    API --> LOG[Terminal + logs/chat_pipeline.*]
    API --> U
```

---

## Models Used

All 3 quantized GGUF models are hosted in [`30souravleo/gemma4-e2b-consumer-q4_k_m.gguf`](https://huggingface.co/30souravleo/gemma4-e2b-consumer-q4_k_m.gguf):

| Role | File | Size | Notes |
| :--- | :--- | :--- | :--- |
| **Fine-Tuned Consumer LLM** | `gemma4-e2b-consumer-q4_k_m.gguf` | ~3.43 GB | Domain fine-tuned Gemma 4 E2B (Q4_K_M). Trained for concise Indian consumer rights answers. |
| **Base Gemma 4 E2B** | `gemma-4-E2B-it-Q4_K_M.gguf` | ~3.11 GB | Official quantized Gemma 4 E2B instruct model (`unsloth/gemma-4-E2B-it-GGUF`). Default in `hf_app.py`. |
| **Fast Lightweight LLM** | `gemma-3-1b-it-Q4_K_M.gguf` | ~768 MB (806 MB on HF) | Official quantized Gemma 3 1B instruct model (`unsloth/gemma-3-1b-it-GGUF`). Recommended for low-RAM laptops (~7.7 tok/s vs ~1 tok/s on 8 GB RAM). |
| **Embedding Model** | `all-MiniLM-L6-v2` | — | SentenceTransformers model used by ChromaDB to embed the dataset and queries. |
| **Fallback Retriever** | Built-in TF-IDF | — | Lightweight cosine-similarity fallback in `app/rag_engine.py` if ChromaDB/SentenceTransformers are unavailable. |

> **Windows runtime note:** `requirements.txt` pins `llama-cpp-python==0.3.36` (CPU wheel via `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`) because `0.3.38`'s prebuilt Windows wheel triggered `0xc000001d` (`STATUS_ILLEGAL_INSTRUCTION`) on AMD Ryzen 5 5600H.

---

## How RAG Works

1. **Knowledge Base:** `data/indian_consumer_rights_rag_200.csv` (200 curated Indian consumer rights Q&A records across 14 categories, including enriched `search_text` for `CR-003` so `"what are my rights as a consumer?"` retrieves **CPA 2019, Section 2(9)** as `#1`).
2. **Persistent Vector Store:** On first run, `ConsumerRAGEngine` embeds all 200 records using `all-MiniLM-L6-v2` and saves them to `data/chroma_db/chroma.sqlite3` (collection: `indian_consumer_rights`).
3. **Safe Follow-Up Query Rewriting:** `rewrite_query_with_history(...)` prepends the previous user question only for short or genuine follow-ups (e.g., `"explain it further"`, `"point by point"`), avoiding mixing unrelated topics.
4. **Thresholded Vector Retrieval:**
   - `ConsumerRAGEngine.search(query, top_k=..., min_score=...)` enforces similarity thresholds inside both **ChromaDB** and the **TF-IDF fallback**.
   - Queries ChromaDB for `max(RAG_TOP_K, 5)` matches; passes only the top `RAG_TOP_K` docs with `score >= RAG_MIN_SCORE` into the LLM prompt and source chips.
   - Uses `RAG_FOLLOWUP_MIN_SCORE` and `CATEGORY_FOLLOW_UPS` to build 4 relevant, factually grounded follow-up suggestion pills without an extra LLM call.

---

## How SSE & Chat Endpoints Work

- **`POST /api/chat` (used by the local UI)**
  - Returns `{ reply, engine, sources, follow_ups, timings }` in one JSON response.
  - Pairs with the blue sparkling **"Generating..."** loader and red **Stop** button (`AbortController`).
- **`POST /api/chat/stream` (Server-Sent Events)**
  - Streams `text/event-stream` responses using `llama-cpp-python`'s `stream=True`, stripping `<|channel>thought...<channel|>` / `<think>...</think>` blocks on the fly.
  - Emits `meta`, `token`, `done`, and `error` events over standard `Authorization: Bearer <token>` auth.

---

## Conversation Memory & Safety Guardrails

- **In-Memory Session History:** Stored per user in `user_histories: dict[str, list[dict]]` (keeps up to **20** clean user/assistant turns in RAM; resets on **New Chat** or restart).
- **Strict Role Alternation:** `_build_messages(...)` always sanitizes the history window to strictly alternate `system → user → assistant → user`, preventing Jinja template errors even when `LLM_HISTORY_TURNS` is odd.
- **Language Rule:** Checks for Devanagari characters (`[\u0900-\u097F]`). English queries receive strictly English replies; Hindi queries receive Hindi replies.
- **Grounding Rule:** `SYSTEM_PROMPT` instructs the model to identify as **NyaySahayak**, present guidance in 2–4 concise bullet points, and only state legal rights/sections/penalties supported by the retrieved context.
- **Clean Fallback:** If inference ever falls back to direct RAG output, it shows only the verified answer and `**Reference:** ...` (no preview-mode banner).

---

## Central Configuration (`.env`)

Restart FastAPI after editing `.env`.

| Variable | Default / Recommended | Purpose |
| :--- | :--- | :--- |
| `LLM_MODEL_PATH` | `models/gemma-3-1b-it-Q4_K_M.gguf` | Local `.gguf` model path (blank auto-picks first `.gguf` in `models/`). |
| `LLM_MAX_TOKENS` | `512` | Max output tokens per reply. |
| `LLM_N_CTX` | `2048` *(avoid `1024` to prevent mid-sentence cutoffs)* | Total context window (prompt + history + output). |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature. |
| `LLM_N_GPU_LAYERS` | `0` | GPU layers (`0` = CPU only). |
| `LLM_N_THREADS` | `2` | CPU threads (`2` benchmarked faster than `4` on 2-core reported CPUs). |
| `LLM_FLASH_ATTN` | `true` | Enables Flash Attention to reduce KV cache overhead. |
| `LLM_HISTORY_TURNS` | `4` *(even number recommended)* | Recent chat messages sent to the LLM. |
| `RAG_CSV_PATH` | `data/indian_consumer_rights_rag_200.csv` | Source Q&A CSV path. |
| `RAG_CHROMA_DIR` | `data/chroma_db` | Persistent ChromaDB folder. |
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers embedding model. |
| `RAG_COLLECTION_NAME` | `indian_consumer_rights` | ChromaDB collection name. |
| `RAG_TOP_K` | `2` | Max RAG docs passed into the LLM prompt. |
| `RAG_MIN_SCORE` | `0.30` | Similarity threshold for RAG context & source chips. |
| `RAG_FOLLOWUP_MIN_SCORE` | `0.25` | Similarity threshold for secondary ChromaDB follow-ups. |
| `LOGS_DIR` | `logs` | Directory for pipeline logs. |

---

## Pipeline Logging (`logs/`)

Every turn prints real-time timestamped steps in the terminal **and** writes to:
- `logs/chat_pipeline.log` — human-readable trace (`🗣️ You`, query rewrite, ChromaDB score/time, model load, `prompt=`, `out=`, `tok/s`, `thinking=`, `🤖 Agent`, and `Turn Done`).
- `logs/chat_pipeline.jsonl` — structured JSON Lines summary for analysis.

---

## Hugging Face Spaces Deployment (ZeroGPU / Gradio)

Deployed live at [`30souravleo/NyaySahayak_AI`](https://huggingface.co/spaces/30souravleo/NyaySahayak_AI) using [hf_app.py](hf_app.py):
- Space `README.md` YAML header uses `sdk: gradio` and `app_file: hf_app.py`.
- Automatically downloads the selected `.gguf` from `30souravleo/gemma4-e2b-consumer-q4_k_m.gguf` via `hf_hub_download(...)`.
- Switch models anytime in **Space Settings → Variables and secrets** by setting `HF_GGUF_FILE` to:
  - `gemma-4-E2B-it-Q4_K_M.gguf`
  - `gemma4-e2b-consumer-q4_k_m.gguf`
  - `gemma-3-1b-it-Q4_K_M.gguf`
- View live logs via the **`≡ Logs`** pill next to the green **`Running on ZERO`** badge.

*(A `Dockerfile` and `.dockerignore` are also included if you later deploy to a self-hosted Docker server or VPS.)*

---

## Project Structure

```text
consumer_rights_chatbot/
├── app/
│   ├── main.py          # FastAPI routes, lifespan preload, fast-path gates, follow-ups, SSE & chat endpoints
│   ├── llm_service.py   # In-process llama-cpp-python loader, language/grounding rules, role sanitizer
│   ├── rag_engine.py    # Persistent ChromaDB + SentenceTransformers (TF-IDF fallback), thresholds, rewriter
│   ├── auth.py          # PBKDF2 auth, session tokens, data/users.xlsx & auth_store.json logging
│   └── logger.py        # Real-time terminal + logs/chat_pipeline.{log,jsonl} writer
├── data/
│   ├── indian_consumer_rights_rag_200.csv
│   ├── chroma_db/       # Persistent ChromaDB SQLite + vector index files
│   ├── auth_store.json
│   └── users.xlsx       # Auto-updated on signup
├── models/
│   ├── gemma-3-1b-it-Q4_K_M.gguf
│   ├── gemma-4-E2B-it-Q4_K_M.gguf
│   └── gemma4-e2b-consumer-q4_k_m.gguf
├── logs/
│   ├── chat_pipeline.log
│   └── chat_pipeline.jsonl
├── static/
│   ├── index.html       # Auth screen + split-screen guide & chat UI
│   ├── styles.css       # Light/Dark Blue themes, 7 chat background themes, sparkling loader
│   └── app.js           # Auth, themes, collapsible guide, dynamic follow-up pills, chat logic
├── hf_app.py            # ZeroGPU-compatible Gradio entrypoint for Hugging Face Spaces
├── Dockerfile           # Optional Docker deployment file
├── .dockerignore
├── .env                 # Central configuration file
├── requirements.txt     # Includes CPU wheel index URL for llama-cpp-python==0.3.36
└── README.md
```

---

## Quick Start (Local Windows / PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

> **Notes:**
> - Close `data/users.xlsx` in Microsoft Excel while users are signing up, otherwise Windows locks the file.
> - After editing files in `static/`, press `Ctrl + Shift + R` in your browser to clear cached assets.
