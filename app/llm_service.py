import os
import re
import glob
import time
import threading
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

from app.logger import log_stage

MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_MODEL_PATH = os.getenv("LLM_MODEL_PATH", "")


def _resolve_path(path_value: str) -> str:
    if not path_value:
        return ""
    return path_value if os.path.isabs(path_value) else os.path.join(BASE_DIR, path_value)

SYSTEM_PROMPT = (
    "You are NyaySahayak, an Indian Consumer Rights Assistant grounded in the Consumer Protection Act, 2019, "
    "CCPA guidelines, RBI/IRDAI/TRAI/DGCA/FSSAI consumer rules, NCH (1915), and the e-Jagriti portal. "
    "LANGUAGE RULE: Always reply strictly in the exact same language as the user's message. "
    "If the user writes in English, you MUST reply ONLY in English (never switch to Hindi or Devanagari). "
    "If the user writes in Hindi, reply in Hindi. "
    "Provide accurate, concise, and actionable guidance strictly for Indian consumer rights and grievance redressal. "
    "GROUNDING RULE: Only state legal rights, sections, timelines, or penalties that are explicitly supported by the Verified Indian Consumer Law Context below. Never invent, guess, or add extra statutory rights or rules from memory. "
    "FORMATTING: When answering consumer rights questions or explaining steps, present your answer in 2-4 clear bullet points (or numbered steps) for readability. Keep greetings and out-of-scope refusals brief. "
    "If a query is not about Indian consumer rights, politely decline and state that you only assist with Indian consumer protection matters. "
    "Do not provide formal legal representation."
)


def _find_gguf_model() -> str | None:
    resolved = _resolve_path(DEFAULT_MODEL_PATH)
    if resolved and os.path.isfile(resolved):
        return resolved
    gguf_files = sorted(glob.glob(os.path.join(MODELS_DIR, "*.gguf")))
    return gguf_files[0] if gguf_files else None


def _strip_thinking_tags(text: str) -> str:
    # Remove Gemma/reasoning thought blocks if present
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


class GemmaLLMService:
    """
    Loads a local quantized Gemma 4 E2B GGUF model directly in-process via llama-cpp-python
    (no external host, Ollama, or llama-server required).

    Place your .gguf file in `models/` (or set the `LLM_MODEL_PATH` env var).
    When you switch to your fine-tuned model later, just drop its .gguf file in `models/`.
    If no .gguf file is found yet (or llama-cpp-python isn't installed), gracefully falls back
    to RAG-preview mode so you can still test retrieval, UI, slides, and auth.
    """

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or _find_gguf_model()
        self._llm = None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self._n_ctx = int(os.getenv("LLM_N_CTX", "2048"))
        self._n_gpu_layers = int(os.getenv("LLM_N_GPU_LAYERS", "0"))
        self._n_threads = int(os.getenv("LLM_N_THREADS", str(os.cpu_count() or 4)))
        self._max_tokens = int(os.getenv("LLM_MAX_TOKENS", "512"))
        self._temperature = float(os.getenv("LLM_TEMPERATURE", "0.3"))
        self._flash_attn = os.getenv("LLM_FLASH_ATTN", "true").strip().lower() in {"1", "true", "yes", "on"}
        self._history_turns = int(os.getenv("LLM_HISTORY_TURNS", "6"))
        self._min_rag_score = float(os.getenv("RAG_MIN_SCORE", "0.30"))

    def _build_messages(self, user_msg: str, history: list[dict], retrieved_docs: list[dict]) -> list[dict]:
        # Only inject relevant RAG chunks to keep CPU prefill fast
        relevant_docs = [d for d in retrieved_docs if d.get("score", 0.0) >= self._min_rag_score]
        context_block = "\n".join(
            f"- [{d['category']} | {d['legal_reference']}] Q: {d['question']} A: {d['answer']}"
            for d in relevant_docs
        )
        has_devanagari = bool(re.search(r"[\u0900-\u097F]", user_msg))
        lang_instruction = (
            "Respond strictly in Hindi."
            if has_devanagari
            else "Respond strictly in English only. Do not use Hindi or Devanagari script."
        )
        system_with_rag = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Verified Indian Consumer Law Context:\n{context_block or 'No specific matching record needed.'}\n\n"
            f"Mandatory Output Language: {lang_instruction}"
        )
        messages = [{"role": "system", "content": system_with_rag}]
        if self._history_turns > 0 and history:
            recent = list(history[-self._history_turns:])
            # Gemma chat templates require strict user/assistant alternation after system
            while recent and recent[0].get("role") != "user":
                recent.pop(0)
            cleaned: list[dict] = []
            for turn in recent:
                role = turn.get("role")
                if role not in ("user", "assistant"):
                    continue
                if cleaned and cleaned[-1]["role"] == role:
                    continue
                cleaned.append({"role": role, "content": turn.get("content", "")})
            # Drop trailing user message so it won't collide with the current user_msg
            if cleaned and cleaned[-1]["role"] == "user":
                cleaned.pop()
            messages.extend(cleaned)
        messages.append({"role": "user", "content": user_msg})
        return messages

    def preload(self) -> bool:
        """Preload the GGUF model at server startup to avoid cold-start delay on first message."""
        loaded, _ = self._ensure_model_loaded()
        return loaded

    def _ensure_model_loaded(self) -> tuple[bool, float]:
        if self._llm is not None:
            return True, 0.0

        with self._lock:
            if self._llm is not None:
                return True, 0.0

            if not self.model_path or not os.path.isfile(self.model_path):
                self.model_path = _find_gguf_model()
            if not self.model_path:
                self._load_error = f"No .gguf model file found in {MODELS_DIR}"
                return False, 0.0

            t0 = time.perf_counter()
            try:
                from llama_cpp import Llama

                model_name = os.path.basename(self.model_path)
                log_stage("Brain", "Model Load", f"Loading local GGUF model: {model_name} ...")
                if self._flash_attn:
                    try:
                        self._llm = Llama(
                            model_path=self.model_path,
                            n_ctx=self._n_ctx,
                            n_gpu_layers=self._n_gpu_layers,
                            n_threads=self._n_threads,
                            flash_attn=True,
                            verbose=False,
                        )
                    except Exception:
                        # Fallback if flash_attn isn't supported for this GGUF/backend
                        self._llm = Llama(
                            model_path=self.model_path,
                            n_ctx=self._n_ctx,
                            n_gpu_layers=self._n_gpu_layers,
                            n_threads=self._n_threads,
                            verbose=False,
                        )
                else:
                    self._llm = Llama(
                        model_path=self.model_path,
                        n_ctx=self._n_ctx,
                        n_gpu_layers=self._n_gpu_layers,
                        n_threads=self._n_threads,
                        verbose=False,
                    )
                load_ms = (time.perf_counter() - t0) * 1000.0
                self._load_error = None
                log_stage("Brain", "Model Load", f"Loaded {model_name} locally in-process [{load_ms / 1000:.3f}s]")
                return True, load_ms
            except Exception as exc:
                load_ms = (time.perf_counter() - t0) * 1000.0
                self._load_error = str(exc)
                log_stage("Brain", "Model Load", f"Failed to load GGUF ({exc}). Using RAG-preview fallback.")
                return False, load_ms

    def _fallback_reply(self, retrieved_docs: list[dict]) -> str:
        if not retrieved_docs or retrieved_docs[0]["score"] < 0.14:
            return (
                "I only assist with Indian consumer rights, the Consumer Protection Act 2019, "
                "NCH (1915), and e-Jagriti grievance redressal. Please ask a consumer-related question."
            )
        top = retrieved_docs[0]
        return (
            f"{top['answer']}\n\n"
            f"**Reference:** {top['legal_reference']}"
        )

    def generate(self, user_msg: str, history: list[dict], retrieved_docs: list[dict]) -> dict:
        messages = self._build_messages(user_msg, history, retrieved_docs)
        loaded, model_load_ms = self._ensure_model_loaded()

        if loaded:
            t_gen = time.perf_counter()
            try:
                with self._lock:
                    resp = self._llm.create_chat_completion(
                        messages=messages,
                        temperature=self._temperature,
                        max_tokens=self._max_tokens,
                    )
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                raw_reply = resp["choices"][0]["message"]["content"] or ""
                had_thinking = ("<|channel>thought" in raw_reply) or ("<think>" in raw_reply)
                reply = _strip_thinking_tags(raw_reply)
                usage = resp.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                tok_per_s = (completion_tokens / (gen_ms / 1000.0)) if gen_ms > 0 and completion_tokens > 0 else 0.0
                return {
                    "reply": reply,
                    "engine": f"llama-cpp:{os.path.basename(self.model_path)}",
                    "model_load_ms": model_load_ms,
                    "ttft_ms": gen_ms,
                    "generation_ms": gen_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "tok_per_s": tok_per_s,
                    "had_thinking": had_thinking,
                    "raw_chars": len(raw_reply),
                }
            except Exception as exc:
                print(f"[LLM] Local inference error ({exc}). Using RAG-preview fallback.")

        reply = self._fallback_reply(retrieved_docs)
        return {
            "reply": reply,
            "engine": "rag-preview-fallback",
            "model_load_ms": model_load_ms,
            "ttft_ms": 0.0,
            "generation_ms": 0.0,
        }

    def generate_stream(self, user_msg: str, history: list[dict], retrieved_docs: list[dict]):
        """
        Yields streaming events:
          {"type": "token", "text": "..."}
          {"type": "done", "reply": "...", "engine": "...", "model_load_ms": ..., "ttft_ms": ..., "generation_ms": ...}
        """
        messages = self._build_messages(user_msg, history, retrieved_docs)
        loaded, model_load_ms = self._ensure_model_loaded()

        if loaded:
            engine = f"llama-cpp:{os.path.basename(self.model_path)}"
            t_gen = time.perf_counter()
            ttft_ms = 0.0
            first_token_seen = False
            raw_parts: list[str] = []
            emitted_parts: list[str] = []
            in_think = False
            pending = ""

            try:
                with self._lock:
                    stream = self._llm.create_chat_completion(
                        messages=messages,
                        temperature=self._temperature,
                        max_tokens=self._max_tokens,
                        stream=True,
                    )
                    for chunk in stream:
                        delta = chunk["choices"][0].get("delta", {}).get("content", "")
                        if not delta:
                            continue

                        raw_parts.append(delta)
                        pending += delta

                        # Suppress reasoning/thought blocks during live streaming
                        if in_think:
                            end_idx = pending.find("<channel|>")
                            tag_len = len("<channel|>")
                            if end_idx == -1:
                                end_idx = pending.find("</think>")
                                tag_len = len("</think>")
                            if end_idx != -1:
                                pending = pending[end_idx + tag_len :]
                                in_think = False
                            else:
                                continue

                        if "<|channel>thought" in pending:
                            before, _, after = pending.partition("<|channel>thought")
                            if before:
                                if not first_token_seen:
                                    ttft_ms = (time.perf_counter() - t_gen) * 1000.0
                                    first_token_seen = True
                                emitted_parts.append(before)
                                yield {"type": "token", "text": before}
                            pending = after
                            in_think = True
                            continue

                        if "<think>" in pending:
                            before, _, after = pending.partition("<think>")
                            if before:
                                if not first_token_seen:
                                    ttft_ms = (time.perf_counter() - t_gen) * 1000.0
                                    first_token_seen = True
                                emitted_parts.append(before)
                                yield {"type": "token", "text": before}
                            pending = after
                            in_think = True
                            continue

                        # Emit safe text when no partial opening tag is at the tail
                        if "<" in pending:
                            cut = pending.rfind("<")
                            if len(pending) - cut < 20:
                                flush = pending[:cut]
                                pending = pending[cut:]
                            else:
                                flush = pending
                                pending = ""
                        else:
                            flush = pending
                            pending = ""

                        if flush:
                            if not first_token_seen:
                                ttft_ms = (time.perf_counter() - t_gen) * 1000.0
                                first_token_seen = True
                            emitted_parts.append(flush)
                            yield {"type": "token", "text": flush}

                if pending and not in_think:
                    if not first_token_seen:
                        ttft_ms = (time.perf_counter() - t_gen) * 1000.0
                    emitted_parts.append(pending)
                    yield {"type": "token", "text": pending}

                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                final_reply = "".join(emitted_parts).strip() or _strip_thinking_tags("".join(raw_parts))
                yield {
                    "type": "done",
                    "reply": final_reply,
                    "engine": engine,
                    "model_load_ms": model_load_ms,
                    "ttft_ms": ttft_ms,
                    "generation_ms": gen_ms,
                }
                return
            except Exception as exc:
                print(f"[LLM] Streaming inference error ({exc}). Using RAG-preview fallback.")

        # Clean fallback when no .gguf model is placed in models/ yet
        reply = self._fallback_reply(retrieved_docs)
        yield {"type": "token", "text": reply}
        yield {
            "type": "done",
            "reply": reply,
            "engine": "rag-preview-fallback",
            "model_load_ms": model_load_ms,
            "ttft_ms": 0.0,
            "generation_ms": 0.0,
        }
