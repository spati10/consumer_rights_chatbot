import os
import json
import threading
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv

IST = timezone(timedelta(hours=5, minutes=30))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

_raw_logs_dir = os.getenv("LOGS_DIR", "logs")
LOGS_DIR = _raw_logs_dir if os.path.isabs(_raw_logs_dir) else os.path.join(BASE_DIR, _raw_logs_dir)
TEXT_LOG_PATH = os.path.join(LOGS_DIR, "chat_pipeline.log")
JSONL_LOG_PATH = os.path.join(LOGS_DIR, "chat_pipeline.jsonl")

_log_lock = threading.Lock()


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def log_step(line: str) -> None:
    """
    Print a real-time timestamped pipeline line immediately to the terminal
    and append it to logs/chat_pipeline.log.
    """
    print(line, flush=True)
    with _log_lock:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(TEXT_LOG_PATH, "a", encoding="utf-8") as tf:
            tf.write(line + "\n")


def log_stage(component: str, step: str, message: str) -> None:
    """Format a step like: [2026-12-25 13:48:20.123] [RAG] [Step 2: ChromaDB] ..."""
    log_step(f"[{_now_ist()}] [{component}] [{step}] {message}")


def log_chat_pipeline(record: dict) -> None:
    """
    Append the structured JSON Lines summary record for a completed/cancelled/errored
    turn to logs/chat_pipeline.jsonl.
    """
    entry = {
        "timestamp": record.get("timestamp") or f"{_now_ist()} IST",
        "request_id": record.get("request_id", ""),
        "endpoint": record.get("endpoint", "/api/chat/stream"),
        "user_id": record.get("user_id", ""),
        "query": record.get("query", ""),
        "rewritten_query": record.get("rewritten_query", ""),
        "rag_mode": record.get("rag_mode", ""),
        "retrieved_count": record.get("retrieved_count", 0),
        "top_score": record.get("top_score"),
        "top_reference": record.get("top_reference", ""),
        "engine": record.get("engine", ""),
        "status": record.get("status", "completed"),
        "rewrite_ms": round(float(record.get("rewrite_ms", 0.0)), 2),
        "rag_retrieval_ms": round(float(record.get("rag_retrieval_ms", 0.0)), 2),
        "model_load_ms": round(float(record.get("model_load_ms", 0.0)), 2),
        "ttft_ms": round(float(record.get("ttft_ms", 0.0)), 2),
        "llm_generation_ms": round(float(record.get("llm_generation_ms", 0.0)), 2),
        "total_ms": round(float(record.get("total_ms", 0.0)), 2),
        "prompt_tokens": int(record.get("prompt_tokens", 0)),
        "completion_tokens": int(record.get("completion_tokens", 0)),
        "tok_per_s": round(float(record.get("tok_per_s", 0.0)), 2),
        "had_thinking": bool(record.get("had_thinking", False)),
        "response_chars": int(record.get("response_chars", 0)),
        "error": record.get("error"),
    }

    with _log_lock:
        os.makedirs(LOGS_DIR, exist_ok=True)
        with open(JSONL_LOG_PATH, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(entry, ensure_ascii=False) + "\n")
