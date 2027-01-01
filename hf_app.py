"""
NyaySahayak AI — ZeroGPU-Compatible Gradio Entrypoint for Hugging Face Spaces.

Space repo setup:
  - Set `sdk: gradio` and `app_file: hf_app.py` in the Space's README.md YAML header
    (OR rename this file to `app.py` when uploading to the Space).
  - Pulls your quantized GGUF model directly from:
      30souravleo/gemma4-e2b-consumer-q4_k_m.gguf
  - Uses your existing ChromaDB RAG (`app/rag_engine.py`) and local GGUF engine (`app/llm_service.py`).
"""

import os
import gradio as gr
from huggingface_hub import hf_hub_download

# ZeroGPU support (graceful no-op decorator if running outside HF Spaces)
try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(func=None, **_kwargs):
        if func is None:
            return lambda f: f
        return func

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Pull directly from your own Hugging Face Model repo (all 3 GGUFs live here!)
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "30souravleo/gemma4-e2b-consumer-q4_k_m.gguf")
GGUF_FILE = os.getenv("HF_GGUF_FILE", "gemma-4-E2B-it-Q4_K_M.gguf")
MODEL_PATH = os.path.join(MODELS_DIR, GGUF_FILE)


def _ensure_model_downloaded() -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 100_000_000:
        print(f"[HF Boot] Found existing model: {MODEL_PATH}", flush=True)
        return MODEL_PATH
    print(f"[HF Boot] Downloading {GGUF_FILE} from {HF_MODEL_REPO} ...", flush=True)
    hf_hub_download(
        repo_id=HF_MODEL_REPO,
        filename=GGUF_FILE,
        local_dir=MODELS_DIR,
        token=os.getenv("HF_TOKEN") or None,
    )
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"[HF Boot] Downloaded {GGUF_FILE} ({size_mb:.1f} MB).", flush=True)
    return MODEL_PATH


# Safe defaults before importing app modules (which read .env / os.environ)
os.environ.setdefault("LLM_MODEL_PATH", f"models/{GGUF_FILE}")
os.environ.setdefault("LLM_N_CTX", "2048")
os.environ.setdefault("LLM_MAX_TOKENS", "512")
os.environ.setdefault("LLM_N_THREADS", "2")
os.environ.setdefault("LLM_HISTORY_TURNS", "4")
os.environ.setdefault("RAG_TOP_K", "2")
os.environ.setdefault("RAG_MIN_SCORE", "0.30")

_ensure_model_downloaded()

# Reuse your existing RAG, LLM, and fast-path logic from app/
from app.rag_engine import ConsumerRAGEngine  # noqa: E402
from app.llm_service import GemmaLLMService  # noqa: E402
from app.main import (  # noqa: E402
    _is_greeting,
    _greeting_reply,
    _is_identity,
    _identity_reply,
    _is_goodbye,
    _goodbye_reply,
    _build_follow_ups,
    DEFAULT_FOLLOW_UPS,
    RAG_TOP_K,
    RAG_MIN_SCORE,
    RAG_FOLLOWUP_MIN_SCORE,
)

rag_engine = ConsumerRAGEngine()
llm_service = GemmaLLMService(model_path=MODEL_PATH)

GUIDE_MD = """
### ⚖️ Consumer Rights Guide (CPA 2019)

**Your 6 Statutory Rights — Section 2(9)**
1. **Right to Safety** — Protection against hazardous goods & services
2. **Right to be Informed** — MRP, expiry, ingredients, country of origin
3. **Right to Choose** — No forced tie-in sales or monopolies
4. **Right to be Heard** — File grievances & receive replies
5. **Right to Seek Redressal** — Refund, replacement & compensation
6. **Right to Consumer Awareness** — Knowledge of laws & portals

---

**Where to File (by Amount Actually Paid)**
| Commission | Amount Paid |
| :--- | :--- |
| District (DCDRC) | Up to ₹50 Lakh |
| State (SCDRC) | Above ₹50L – ₹2 Crore |
| National (NCDRC) | Above ₹2 Crore |

- **₹0 Filing Fee** for claims up to ₹5 Lakh · **2-Year** limitation · No lawyer required.

---

**3-Step Escalation Ladder**
1. **Company Grievance Officer** — Email with invoice & proof (48 hr ack, 1 month resolution for e-commerce).
2. **National Consumer Helpline (NCH)** — Call **1915** | WhatsApp **8800001915** | `consumerhelpline.gov.in`
3. **e-Jagriti Portal** — Online filing & virtual hearings at `e-jagriti.gov.in`

---

**Common Illegal Practices**
- **Dark Patterns (CCPA 2023):** Drip pricing, basket sneaking, subscription traps
- **Restaurant Service Charge:** Strictly voluntary
- **Failed UPI / ATM Debits:** Auto-reversal T+1 (UPI) / T+5 (ATM), else ₹100/day penalty
- **Above-MRP Charging:** Illegal under Legal Metrology Rules
"""


@gpu_decorator
def respond(user_msg: str, chat_history: list[dict]):
    msg = (user_msg or "").strip()
    if not msg:
        return ("", chat_history, *[gr.update() for _ in range(4)], gr.update())

    # Convert Gradio message list into clean LLM history (current session only)
    llm_history = [
        {"role": m["role"], "content": m["content"]}
        for m in (chat_history or [])
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]

    if _is_greeting(msg):
        reply = _greeting_reply("")
        follow_ups = DEFAULT_FOLLOW_UPS
    elif _is_identity(msg):
        reply = _identity_reply()
        follow_ups = DEFAULT_FOLLOW_UPS
    elif _is_goodbye(msg):
        reply = _goodbye_reply("")
        follow_ups = DEFAULT_FOLLOW_UPS
    else:
        search_query = rag_engine.rewrite_query_with_history(msg, llm_history)
        retrieved_all = rag_engine.search(
            search_query,
            top_k=max(RAG_TOP_K, 5),
            min_score=min(RAG_MIN_SCORE, RAG_FOLLOWUP_MIN_SCORE),
        )
        retrieved = [d for d in retrieved_all if d.get("score", 0.0) >= RAG_MIN_SCORE][:RAG_TOP_K]
        result = llm_service.generate(msg, llm_history, retrieved)
        reply = result["reply"]

        sources = [
            f"{d['sub_topic']} ({d['legal_reference']})"
            for d in retrieved[:RAG_TOP_K]
            if d.get("score", 0.0) >= RAG_MIN_SCORE
        ]
        if sources:
            reply += "\n\n*Sources: " + " · ".join(sources) + "*"
        follow_ups = _build_follow_ups(msg, retrieved_all)

    new_history = list(chat_history or []) + [
        {"role": "user", "content": msg},
        {"role": "assistant", "content": reply},
    ]
    padded = (follow_ups or DEFAULT_FOLLOW_UPS)[:4]
    while len(padded) < 4:
        padded.append(DEFAULT_FOLLOW_UPS[len(padded)])
    btn_updates = [gr.update(value=item["label"]) for item in padded]
    return ("", new_history, *btn_updates, padded)


def build_demo() -> gr.Blocks:
    initial_prompts = DEFAULT_FOLLOW_UPS[:4]
    with gr.Blocks(title="NyaySahayak AI — Indian Consumer Rights Chatbot") as demo:
        gr.Markdown(
            "# ⚖️ NyaySahayak AI\n"
            "Your Indian Consumer Rights & Grievance Redressal Assistant · "
            "Grounded in **Consumer Protection Act, 2019**, **NCH (1915)** & **e-Jagriti**"
        )
        follow_up_state = gr.State(initial_prompts)

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                with gr.Accordion("📘 Consumer Rights Guide", open=True):
                    gr.Markdown(GUIDE_MD)

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    value=[
                        {
                            "role": "assistant",
                            "content": (
                                "Hello! I'm **NyaySahayak**, your Indian Consumer Rights Assistant. "
                                "Ask me about defective products, e-commerce refunds, UPI/banking delays, "
                                "restaurant service charges, or filing on **e-Jagriti**."
                            ),
                        }
                    ],
                    height=460,
                    label="Chat",
                )

                with gr.Row():
                    s_btns = [
                        gr.Button(item["label"], size="sm", variant="secondary")
                        for item in initial_prompts
                    ]

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Describe your consumer issue or ask a follow-up...",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("New Chat", variant="stop", scale=1)

        outputs = [msg_box, chatbot, *s_btns, follow_up_state]
        msg_box.submit(respond, [msg_box, chatbot], outputs)
        send_btn.click(respond, [msg_box, chatbot], outputs)

        def _click_suggestion(idx: int, prompts: list[dict], chat_history: list[dict]):
            if prompts and idx < len(prompts):
                return respond(prompts[idx]["prompt"], chat_history)
            return ("", chat_history, *[gr.update() for _ in range(4)], prompts)

        for i, btn in enumerate(s_btns):
            btn.click(
                lambda p, h, idx=i: _click_suggestion(idx, p, h),
                [follow_up_state, chatbot],
                outputs,
            )

        def _clear():
            return (
                "",
                [
                    {
                        "role": "assistant",
                        "content": "Chat history cleared! Ask me any Indian consumer rights question.",
                    }
                ],
                *[gr.update(value=item["label"]) for item in DEFAULT_FOLLOW_UPS[:4]],
                DEFAULT_FOLLOW_UPS[:4],
            )

        clear_btn.click(_clear, [], outputs)

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
