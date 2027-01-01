import os
import re
import json
import time
import uuid
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

from app.auth import signup_user, login_user, get_session_user, logout_user
from app.rag_engine import ConsumerRAGEngine
from app.llm_service import GemmaLLMService
from app.logger import log_chat_pipeline, log_stage, log_step

STATIC_DIR = os.path.join(BASE_DIR, "static")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "2"))
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.30"))
RAG_FOLLOWUP_MIN_SCORE = float(os.getenv("RAG_FOLLOWUP_MIN_SCORE", "0.25"))

rag_engine = ConsumerRAGEngine()
llm_service = GemmaLLMService()

GREETING_PATTERN = re.compile(
    r"^(hi+|h+i+i*|hlo+|h+e+l+o+|h+e+y+|namaste+|namaskar+|pranam|good\s*(morning|afternoon|evening|day)|howdy|greetings|sup)(\s+there)?[\s!.?,]*$",
    re.IGNORECASE,
)

IDENTITY_PATTERN = re.compile(
    r"^(what('?s|\s+is)\s+your\s+name|who\s+are\s+you|tell\s+me\s+your\s+name|your\s+name|may\s+i\s+know\s+your\s+name)[\s!.?,]*$",
    re.IGNORECASE,
)

GOODBYE_PATTERN = re.compile(
    r"^(bye+|b+y+e+|good\s*bye+|see\s*(you|ya|u)\s*(later|soon)?|take\s*care|cya|tata|farewell|alvida|thanks?\s*,?\s*(bye|goodbye)?)[\s!.?,]*$",
    re.IGNORECASE,
)


DEFAULT_FOLLOW_UPS = [
    {"label": "Restaurant service charge", "prompt": "A restaurant forced me to pay 10% service charge. What can I do?"},
    {"label": "Failed UPI penalty", "prompt": "₹5,000 was debited via UPI 4 days ago and failed. What is the RBI rule?"},
    {"label": "File on e-Jagriti", "prompt": "How do I file a complaint on e-Jagriti without a lawyer?"},
    {"label": "What is Drip Pricing?", "prompt": "What is Drip Pricing under CCPA rules?"},
]


def _shorten_label(text: str, max_len: int = 34) -> str:
    clean = text.strip().rstrip("?.!")
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rsplit(" ", 1)[0] + "…"


CATEGORY_FOLLOW_UPS: dict[str, list[dict]] = {
    "E-Commerce & Dark Patterns": [
        {"label": "E-commerce rules in India?", "prompt": "What are the Consumer Protection (E-Commerce) Rules, 2020 in India?"},
        {"label": "How to complain against e-commerce?", "prompt": "How can I complain against an e-commerce platform for refusing a refund?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "What is the e-Jagriti portal and how do I file a complaint on it?"},
        {"label": "Grievance Officer time limit?", "prompt": "How long does an e-commerce Grievance Officer have to acknowledge and resolve a complaint?"},
        {"label": "What are illegal Dark Patterns?", "prompt": "What are Dark Patterns banned under CCPA Guidelines, 2023?"},
    ],
    "Banking & Financial Services": [
        {"label": "Failed UPI / ATM penalty rule?", "prompt": "What is the RBI auto-reversal timeline and ₹100/day penalty for failed UPI or ATM transactions?"},
        {"label": "How to contact RBI Ombudsman?", "prompt": "How do I file a complaint with the RBI Integrated Ombudsman?"},
        {"label": "Unauthorized bank fraud rule?", "prompt": "What is my liability for unauthorized bank or digital transaction fraud under RBI rules?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a banking deficiency complaint on e-Jagriti?"},
    ],
    "Food Safety, Hotels & Restaurants": [
        {"label": "Restaurant service charge rule?", "prompt": "Is restaurant service charge mandatory in India under CCPA guidelines?"},
        {"label": "Charging above MRP rule?", "prompt": "What can I do if a shopkeeper charges more than the printed MRP on a packaged item?"},
        {"label": "How to complain to FSSAI?", "prompt": "How do I report expired, stale, or adulterated food to FSSAI?"},
        {"label": "How to complain on NCH 1915?", "prompt": "How do I lodge a complaint on the National Consumer Helpline (1915)?"},
    ],
    "Coaching, Education & EdTech": [
        {"label": "Can colleges keep certificates?", "prompt": "Can a college or university withhold my original marksheets or certificates?"},
        {"label": "Coaching fee refund rules?", "prompt": "Can I claim a fee refund from a coaching institute or EdTech platform?"},
        {"label": "How to complain to UGC / AICTE?", "prompt": "How do I complain against an educational institution to UGC, AICTE, or the Consumer Commission?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a fee refund complaint on e-Jagriti?"},
    ],
    "Airlines, Railways & Travel": [
        {"label": "Flight delay/cancel refund?", "prompt": "What compensation or refund am I entitled to for a cancelled or delayed flight under DGCA rules?"},
        {"label": "Lost baggage rules?", "prompt": "What can I claim if an airline loses or damages my checked baggage?"},
        {"label": "How to complain on AirSewa?", "prompt": "How do I file an airline grievance on AirSewa or NCH (1915)?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a travel service deficiency complaint on e-Jagriti?"},
    ],
    "Healthcare & Medical Negligence": [
        {"label": "Medical negligence remedies?", "prompt": "Can I file a consumer complaint for medical negligence against a private hospital or doctor?"},
        {"label": "Hospital overcharging rule?", "prompt": "What can I do if a hospital overcharges or refuses to share itemized bills and medical records?"},
        {"label": "Health insurance claim rejected?", "prompt": "How do I escalate a wrongly rejected health insurance claim to the Insurance Ombudsman?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a healthcare complaint on e-Jagriti?"},
    ],
    "Automobiles, Electronics & Warranty": [
        {"label": "Defective product rights?", "prompt": "What are my rights under CPA 2019 if a product under warranty is defective?"},
        {"label": "No return policy valid?", "prompt": "Is a 'No Return / No Refund' sign legally valid for defective goods in India?"},
        {"label": "Product liability claim?", "prompt": "When can I claim compensation from a manufacturer under Product Liability?"},
        {"label": "How to complain on e-Jagriti?", "prompt": "How do I file a defective product or warranty complaint on e-Jagriti?"},
    ],
    "Product Liability & CCPA": [
        {"label": "Charging above MRP rule?", "prompt": "What legal action applies if a seller charges more than the printed MRP?"},
        {"label": "Misleading ad penalty?", "prompt": "What action can CCPA take against false or misleading advertisements?"},
        {"label": "What is Product Liability?", "prompt": "What is Product Liability under the Consumer Protection Act, 2019?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a complaint on e-Jagriti?"},
    ],
    "Real Estate & Housing": [
        {"label": "Delayed flat possession?", "prompt": "What are my remedies if a builder delays handing over possession of my flat?"},
        {"label": "RERA vs Consumer Commission?", "prompt": "Can a homebuyer choose between RERA and the Consumer Commission?"},
        {"label": "Refund with interest rule?", "prompt": "Can I claim a full refund with interest from a defaulting builder?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a real estate complaint on e-Jagriti?"},
    ],
    "Telecom & Digital Services": [
        {"label": "Wrong billing / SIM issue?", "prompt": "How do I complain against a telecom operator for wrong billing or unauthorized deductions?"},
        {"label": "Auto-debit subscription trap?", "prompt": "What can I do if an app keeps auto-debiting my subscription without consent?"},
        {"label": "Cyber fraud helpline 1930?", "prompt": "What should I do immediately after an online payment scam in India?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "How do I file a service deficiency complaint on e-Jagriti?"},
    ],
    "Jurisdiction & Filing": [
        {"label": "Which Commission applies?", "prompt": "How do District, State, and National Consumer Commissions divide jurisdiction by amount paid?"},
        {"label": "Filing fee & lawyer needed?", "prompt": "What is the filing fee for consumer cases and do I need a lawyer?"},
        {"label": "Step-by-step e-Jagriti filing?", "prompt": "How do I file a complaint step by step on the e-Jagriti portal?"},
        {"label": "What is the 2-year limit?", "prompt": "What is the limitation period to file a consumer complaint under CPA 2019?"},
    ],
    "Appeals & Enforcement": [
        {"label": "Time limit to appeal?", "prompt": "What is the time limit to appeal a District or State Commission order?"},
        {"label": "If company ignores order?", "prompt": "What happens if a company refuses to comply with a Consumer Commission order?"},
        {"label": "What is e-Jagriti portal?", "prompt": "Can I track hearings and orders on e-Jagriti?"},
        {"label": "Do I need a lawyer?", "prompt": "Do I need a lawyer to file or pursue a consumer appeal?"},
    ],
    "Core Rights & Act Basics": [
        {"label": "6 statutory consumer rights?", "prompt": "What are the 6 statutory consumer rights under CPA 2019 Section 2(9)?"},
        {"label": "Who is a 'consumer'?", "prompt": "Who qualifies as a consumer under the Consumer Protection Act, 2019?"},
        {"label": "What is the e-Jagriti portal?", "prompt": "What is the e-Jagriti portal and how do I file a complaint on it?"},
        {"label": "How to complain on NCH 1915?", "prompt": "How do I register a free grievance on the National Consumer Helpline (1915)?"},
    ],
}


def _detect_topic_category(user_msg: str, retrieved: list[dict]) -> str:
    msg_lower = user_msg.lower()
    # Check clear domain keywords first (handles typos like "default product")
    if any(k in msg_lower for k in ("amazon", "flipkart", "myntra", "meesho", "e-commerce", "ecommerce", "online order", "dark pattern")):
        return "E-Commerce & Dark Patterns"
    if any(k in msg_lower for k in ("upi", "atm", "bank", "credit card", "debit card", "loan", "rbi", "emi")):
        return "Banking & Financial Services"
    if any(k in msg_lower for k in ("restaurant", "hotel", "service charge", "fssai", "food", "expired", "mrp", "chip", "packet", "shopkeeper")):
        return "Food Safety, Hotels & Restaurants"
    if any(k in msg_lower for k in ("college", "university", "school", "coaching", "tuition", "certificate", "marksheet", "ugc", "aicte", "edtech")):
        return "Coaching, Education & EdTech"
    if any(k in msg_lower for k in ("flight", "airline", "dgca", "baggage", "train", "irctc", "railway", "ticket")):
        return "Airlines, Railways & Travel"
    if any(k in msg_lower for k in ("hospital", "doctor", "medical", "surgery", "medicine", "health insurance")):
        return "Healthcare & Medical Negligence"
    if any(k in msg_lower for k in ("builder", "flat", "rera", "possession", "apartment", "housing", "developer")):
        return "Real Estate & Housing"
    if any(k in msg_lower for k in ("warranty", "laptop", "phone", "car", "bike", "vehicle", "electronics", "appliance")):
        return "Automobiles, Electronics & Warranty"
    if any(k in msg_lower for k in ("telecom", "sim", "broadband", "jio", "airtel", "vi ", "subscription", "auto-debit", "scam", "fraud")):
        return "Telecom & Digital Services"
    if any(k in msg_lower for k in ("appeal", "execution", "penalty", "comply", "order")):
        return "Appeals & Enforcement"
    if any(k in msg_lower for k in ("e-jagriti", "ejagriti", "vcn", "commission", "district", "state commission", "national commission", "file")):
        return "Jurisdiction & Filing"

    if retrieved:
        return retrieved[0].get("category") or "Core Rights & Act Basics"
    return "Core Rights & Act Basics"


def _build_follow_ups(user_msg: str, retrieved: list[dict]) -> list[dict]:
    """Generate up to 4 highly relevant, factually grounded follow-up chips (zero extra LLM latency)."""
    if not retrieved:
        return DEFAULT_FOLLOW_UPS

    top_ref = (retrieved[0].get("legal_reference") or "").lower()
    if "out of scope" in top_ref or retrieved[0].get("score", 0.0) < RAG_MIN_SCORE:
        return DEFAULT_FOLLOW_UPS

    topic_cat = _detect_topic_category(user_msg, retrieved)
    msg_words = set(re.findall(r"[a-z0-9]+", user_msg.lower()))
    suggestions: list[dict] = []
    seen_labels: set[str] = set()

    def _is_too_similar_to_query(label: str, prompt: str) -> bool:
        p_words = set(re.findall(r"[a-z0-9]+", prompt.lower())) - {
            "what", "is", "the", "a", "an", "in", "on", "to", "for", "of", "how", "do", "i", "can", "are", "my"
        }
        if not p_words:
            return False
        overlap = len(p_words.intersection(msg_words)) / len(p_words)
        return overlap >= 0.72

    def _add(label: str, prompt: str):
        key = label.strip().lower()
        if not key or key in seen_labels or len(suggestions) >= 4:
            return
        if _is_too_similar_to_query(label, prompt):
            return
        seen_labels.add(key)
        suggestions.append({"label": label.strip(), "prompt": prompt.strip()})

    # 1. Start with curated, factually verified follow-ups for this exact topic
    for item in CATEGORY_FOLLOW_UPS.get(topic_cat, []):
        _add(item["label"], item["prompt"])

    # 2. Fill any remaining slot with closely matching secondary ChromaDB docs from the SAME category
    if len(suggestions) < 4:
        for doc in retrieved[1:]:
            if doc.get("score", 0.0) < RAG_FOLLOWUP_MIN_SCORE:
                continue
            if doc.get("category") != topic_cat:
                continue
            ref = (doc.get("legal_reference") or "").lower()
            if "out of scope" in ref:
                continue
            sub = (doc.get("sub_topic") or "").strip()
            q = (doc.get("question") or "").strip()
            if q and sub:
                _add(_shorten_label(sub), q)

    # 3. Fallback safety net (never show unrelated random chips)
    if len(suggestions) < 4:
        for item in CATEGORY_FOLLOW_UPS["Core Rights & Act Basics"]:
            _add(item["label"], item["prompt"])

    return suggestions[:4] or DEFAULT_FOLLOW_UPS


def _is_greeting(text: str) -> bool:
    return bool(GREETING_PATTERN.match(text.strip()))


def _is_identity(text: str) -> bool:
    return bool(IDENTITY_PATTERN.match(text.strip()))


def _identity_reply() -> str:
    return (
        "I'm **NyaySahayak**, your Indian Consumer Rights Assistant grounded in the "
        "Consumer Protection Act, 2019, NCH (1915), and e-Jagriti. How can I help you today?"
    )


def _is_goodbye(text: str) -> bool:
    return bool(GOODBYE_PATTERN.match(text.strip()))


def _goodbye_reply(user_name: str) -> str:
    first = (user_name or "").strip().split(" ")[0]
    name_part = f", {first}" if first else ""
    return (
        f"Goodbye{name_part}! Feel free to come back anytime you have an Indian consumer rights question. "
        "Remember, you can also reach the National Consumer Helpline (NCH) at **1915** or visit **e-jagriti.gov.in**."
    )


def _greeting_reply(user_name: str) -> str:
    first = (user_name or "").strip().split(" ")[0]
    hello = f"Hello {first}!" if first else "Hello!"
    return (
        f"{hello} How can I help you with Indian consumer rights today? "
        "You can ask about defective products, e-commerce refunds, UPI/banking delays, "
        "restaurant service charges, or filing a complaint on NCH (1915) / e-Jagriti."
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    llm_service.preload()
    yield


app = FastAPI(title="NyaySahayak — Indian Consumer Rights AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# In-memory per-user conversation history: user_id -> list[{"role", "content"}]
user_histories: dict[str, list[dict]] = {}


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str
    phone: str = ""
    city: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


class ChatRequest(BaseModel):
    message: str


def _extract_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return authorization.strip()


@app.get("/")
def serve_home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/auth/signup")
def api_signup(req: SignupRequest):
    try:
        return signup_user(req.name, req.email, req.password, req.phone, req.city)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/auth/login")
def api_login(req: LoginRequest):
    try:
        return login_user(req.email, req.password)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.post("/api/auth/logout")
def api_logout(authorization: str | None = Header(default=None)):
    token = _extract_token(authorization)
    logout_user(token)
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def api_me(authorization: str | None = Header(default=None)):
    user = get_session_user(_extract_token(authorization))
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": user}


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
def api_chat(req: ChatRequest, authorization: str | None = Header(default=None)):
    user = get_session_user(_extract_token(authorization))
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to use the chatbot.")

    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    request_id = str(uuid.uuid4())[:8]
    t_total = time.perf_counter()
    uid = user["user_id"]
    history = user_histories.setdefault(uid, [])

    log_step(f"🗣️ You   : {msg}")

    # Fast-path for simple greetings (no RAG / LLM call needed)
    if _is_greeting(msg):
        reply = _greeting_reply(user.get("name", ""))
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": reply})
        if len(history) > 20:
            user_histories[uid] = history[-20:]
        total_ms = (time.perf_counter() - t_total) * 1000.0
        log_stage("Brain", "Step 1: Greeting Gate", "Bypassed RAG & Gemma (instant greeting reply)")
        log_step(f"🤖 Agent : {reply}")
        log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: greeting-fastpath")
        log_chat_pipeline({
            "request_id": request_id,
            "endpoint": "/api/chat",
            "user_id": uid,
            "query": msg,
            "rewritten_query": msg,
            "rag_mode": "bypassed",
            "retrieved_count": 0,
            "top_score": None,
            "top_reference": "",
            "engine": "greeting-fastpath",
            "status": "completed",
            "rewrite_ms": 0.0,
            "rag_retrieval_ms": 0.0,
            "model_load_ms": 0.0,
            "ttft_ms": total_ms,
            "llm_generation_ms": 0.0,
            "total_ms": total_ms,
            "response_chars": len(reply),
        })
        return {"reply": reply, "engine": "greeting-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS}

    # Fast-path for identity questions ("what is your name?", "who are you?")
    if _is_identity(msg):
        reply = _identity_reply()
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": reply})
        if len(history) > 20:
            user_histories[uid] = history[-20:]
        total_ms = (time.perf_counter() - t_total) * 1000.0
        log_stage("Brain", "Step 1: Identity Gate", "Bypassed RAG & Gemma (instant identity reply)")
        log_step(f"🤖 Agent : {reply}")
        log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: identity-fastpath")
        log_chat_pipeline({
            "request_id": request_id,
            "endpoint": "/api/chat",
            "user_id": uid,
            "query": msg,
            "rewritten_query": msg,
            "rag_mode": "bypassed",
            "retrieved_count": 0,
            "top_score": None,
            "top_reference": "",
            "engine": "identity-fastpath",
            "status": "completed",
            "rewrite_ms": 0.0,
            "rag_retrieval_ms": 0.0,
            "model_load_ms": 0.0,
            "ttft_ms": total_ms,
            "llm_generation_ms": 0.0,
            "total_ms": total_ms,
            "response_chars": len(reply),
        })
        return {"reply": reply, "engine": "identity-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS}

    # Fast-path for simple goodbyes (no RAG / LLM call needed)
    if _is_goodbye(msg):
        reply = _goodbye_reply(user.get("name", ""))
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": reply})
        if len(history) > 20:
            user_histories[uid] = history[-20:]
        total_ms = (time.perf_counter() - t_total) * 1000.0
        log_stage("Brain", "Step 1: Goodbye Gate", "Bypassed RAG & Gemma (instant goodbye reply)")
        log_step(f"🤖 Agent : {reply}")
        log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: goodbye-fastpath")
        log_chat_pipeline({
            "request_id": request_id,
            "endpoint": "/api/chat",
            "user_id": uid,
            "query": msg,
            "rewritten_query": msg,
            "rag_mode": "bypassed",
            "retrieved_count": 0,
            "top_score": None,
            "top_reference": "",
            "engine": "goodbye-fastpath",
            "status": "completed",
            "rewrite_ms": 0.0,
            "rag_retrieval_ms": 0.0,
            "model_load_ms": 0.0,
            "ttft_ms": total_ms,
            "llm_generation_ms": 0.0,
            "total_ms": total_ms,
            "response_chars": len(reply),
        })
        return {"reply": reply, "engine": "goodbye-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS}

    # Context-aware vector search query rewriting
    t_rewrite = time.perf_counter()
    search_query = rag_engine.rewrite_query_with_history(msg, history)
    rewrite_ms = (time.perf_counter() - t_rewrite) * 1000.0
    if search_query != msg:
        log_stage("Brain", "Step 0: Query Rewrite", f'"{msg}" -> "{search_query}" [{rewrite_ms / 1000:.3f}s]')

    t_rag = time.perf_counter()
    retrieved_all = rag_engine.search(search_query, top_k=max(RAG_TOP_K, 5), min_score=min(RAG_MIN_SCORE, RAG_FOLLOWUP_MIN_SCORE))
    retrieved = [d for d in retrieved_all if d.get("score", 0.0) >= RAG_MIN_SCORE][:RAG_TOP_K]
    rag_ms = (time.perf_counter() - t_rag) * 1000.0
    follow_ups = _build_follow_ups(msg, retrieved_all)
    top_ref = retrieved[0]["legal_reference"] if retrieved else "none"
    top_score = retrieved[0]["score"] if retrieved else 0.0
    log_stage(
        "Brain",
        "Step 1: Knowledge/Retriever",
        f'Query: "{search_query}" -> Top match: "{top_ref}" | Score: {top_score:.3f} ({rag_engine.mode}, docs={len(retrieved)}) [{rag_ms / 1000:.3f}s]',
    )

    result = llm_service.generate(msg, history, retrieved)
    total_ms = (time.perf_counter() - t_total) * 1000.0
    p_tok = result.get("prompt_tokens", 0)
    c_tok = result.get("completion_tokens", 0)
    tps = result.get("tok_per_s", 0.0)
    think_tag = " | thinking=YES" if result.get("had_thinking") else " | thinking=NO"
    log_stage(
        "Brain",
        "Step 2: Gemma Model",
        f'Generated reply ({result["engine"]}, {len(result["reply"])} chars, '
        f'prompt={p_tok}t, out={c_tok}t, speed={tps:.2f} tok/s{think_tag}) '
        f'[{result.get("generation_ms", 0.0) / 1000:.3f}s]',
    )
    log_step(f"🤖 Agent : {result['reply'].replace(chr(10), ' ')}")
    log_stage(
        "Pipeline",
        "Step 3: Turn Done",
        f'Total latency: {total_ms / 1000:.3f}s | RAG: {rag_ms / 1000:.3f}s | '
        f'LLM: {result.get("generation_ms", 0.0) / 1000:.3f}s | {c_tok}t @ {tps:.2f} tok/s | Source: {result["engine"]}',
    )

    # Store clean turns (never store raw RAG chunks in history)
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": result["reply"]})
    if len(history) > 20:
        user_histories[uid] = history[-20:]

    sources = [
        {"sub_topic": d["sub_topic"], "reference": d["legal_reference"]}
        for d in retrieved[:RAG_TOP_K]
        if d.get("score", 0.0) >= RAG_MIN_SCORE
    ]
    log_chat_pipeline({
        "request_id": request_id,
        "endpoint": "/api/chat",
        "user_id": uid,
        "query": msg,
        "rewritten_query": search_query,
        "rag_mode": rag_engine.mode,
        "retrieved_count": len(retrieved),
        "top_score": retrieved[0]["score"] if retrieved else None,
        "top_reference": retrieved[0]["legal_reference"] if retrieved else "",
        "engine": result["engine"],
        "status": "completed",
        "rewrite_ms": rewrite_ms,
        "rag_retrieval_ms": rag_ms,
        "model_load_ms": result.get("model_load_ms", 0.0),
        "ttft_ms": result.get("ttft_ms", 0.0),
        "llm_generation_ms": result.get("generation_ms", 0.0),
        "total_ms": total_ms,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "tok_per_s": tps,
        "had_thinking": result.get("had_thinking", False),
        "response_chars": len(result["reply"]),
    })

    return {
        "reply": result["reply"],
        "engine": result["engine"],
        "sources": sources,
        "follow_ups": follow_ups,
        "timings": {
            "rag_retrieval_ms": round(rag_ms, 1),
            "ttft_ms": round(result.get("ttft_ms", 0.0), 1),
            "llm_generation_ms": round(result.get("generation_ms", 0.0), 1),
            "total_ms": round(total_ms, 1),
        },
    }


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest, authorization: str | None = Header(default=None)):
    user = get_session_user(_extract_token(authorization))
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to use the chatbot.")

    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    request_id = str(uuid.uuid4())[:8]
    uid = user["user_id"]

    def event_generator():
        t_total = time.perf_counter()
        history = user_histories.setdefault(uid, [])
        status = "completed"
        error_msg = None
        final_reply = ""
        engine = ""
        model_load_ms = 0.0
        ttft_ms = 0.0
        generation_ms = 0.0

        log_step(f"🗣️ You   : {msg}")

        # Fast-path for simple greetings (no RAG / LLM call needed)
        if _is_greeting(msg):
            reply = _greeting_reply(user.get("name", ""))
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 20:
                user_histories[uid] = history[-20:]
            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_stage("Brain", "Step 1: Greeting Gate", "Bypassed RAG & Gemma (instant greeting reply)")
            log_step(f"🤖 Agent : {reply}")
            log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: greeting-fastpath")
            log_chat_pipeline({
                "request_id": request_id,
                "endpoint": "/api/chat/stream",
                "user_id": uid,
                "query": msg,
                "rewritten_query": msg,
                "rag_mode": "bypassed",
                "retrieved_count": 0,
                "top_score": None,
                "top_reference": "",
                "engine": "greeting-fastpath",
                "status": "completed",
                "rewrite_ms": 0.0,
                "rag_retrieval_ms": 0.0,
                "model_load_ms": 0.0,
                "ttft_ms": total_ms,
                "llm_generation_ms": 0.0,
                "total_ms": total_ms,
                "response_chars": len(reply),
            })
            yield _sse_event("meta", {"request_id": request_id, "sources": [], "rag_mode": "bypassed"})
            yield _sse_event("token", {"text": reply})
            yield _sse_event("done", {"request_id": request_id, "engine": "greeting-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS})
            return

        # Fast-path for identity questions ("what is your name?", "who are you?")
        if _is_identity(msg):
            reply = _identity_reply()
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 20:
                user_histories[uid] = history[-20:]
            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_stage("Brain", "Step 1: Identity Gate", "Bypassed RAG & Gemma (instant identity reply)")
            log_step(f"🤖 Agent : {reply}")
            log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: identity-fastpath")
            log_chat_pipeline({
                "request_id": request_id,
                "endpoint": "/api/chat/stream",
                "user_id": uid,
                "query": msg,
                "rewritten_query": msg,
                "rag_mode": "bypassed",
                "retrieved_count": 0,
                "top_score": None,
                "top_reference": "",
                "engine": "identity-fastpath",
                "status": "completed",
                "rewrite_ms": 0.0,
                "rag_retrieval_ms": 0.0,
                "model_load_ms": 0.0,
                "ttft_ms": total_ms,
                "llm_generation_ms": 0.0,
                "total_ms": total_ms,
                "response_chars": len(reply),
            })
            yield _sse_event("meta", {"request_id": request_id, "sources": [], "rag_mode": "bypassed"})
            yield _sse_event("token", {"text": reply})
            yield _sse_event("done", {"request_id": request_id, "engine": "identity-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS})
            return

        # Fast-path for simple goodbyes (no RAG / LLM call needed)
        if _is_goodbye(msg):
            reply = _goodbye_reply(user.get("name", ""))
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 20:
                user_histories[uid] = history[-20:]
            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_stage("Brain", "Step 1: Goodbye Gate", "Bypassed RAG & Gemma (instant goodbye reply)")
            log_step(f"🤖 Agent : {reply}")
            log_stage("Pipeline", "Step 3: Turn Done", f"Total latency: {total_ms / 1000:.3f}s | Source: goodbye-fastpath")
            log_chat_pipeline({
                "request_id": request_id,
                "endpoint": "/api/chat/stream",
                "user_id": uid,
                "query": msg,
                "rewritten_query": msg,
                "rag_mode": "bypassed",
                "retrieved_count": 0,
                "top_score": None,
                "top_reference": "",
                "engine": "goodbye-fastpath",
                "status": "completed",
                "rewrite_ms": 0.0,
                "rag_retrieval_ms": 0.0,
                "model_load_ms": 0.0,
                "ttft_ms": total_ms,
                "llm_generation_ms": 0.0,
                "total_ms": total_ms,
                "response_chars": len(reply),
            })
            yield _sse_event("meta", {"request_id": request_id, "sources": [], "rag_mode": "bypassed"})
            yield _sse_event("token", {"text": reply})
            yield _sse_event("done", {"request_id": request_id, "engine": "goodbye-fastpath", "sources": [], "follow_ups": DEFAULT_FOLLOW_UPS})
            return

        t_rewrite = time.perf_counter()
        search_query = rag_engine.rewrite_query_with_history(msg, history)
        rewrite_ms = (time.perf_counter() - t_rewrite) * 1000.0
        if search_query != msg:
            log_stage("Brain", "Step 0: Query Rewrite", f'"{msg}" -> "{search_query}" [{rewrite_ms / 1000:.3f}s]')

        t_rag = time.perf_counter()
        retrieved_all = rag_engine.search(search_query, top_k=max(RAG_TOP_K, 5), min_score=min(RAG_MIN_SCORE, RAG_FOLLOWUP_MIN_SCORE))
        retrieved = [d for d in retrieved_all if d.get("score", 0.0) >= RAG_MIN_SCORE][:RAG_TOP_K]
        rag_ms = (time.perf_counter() - t_rag) * 1000.0
        follow_ups = _build_follow_ups(msg, retrieved_all)
        top_ref = retrieved[0]["legal_reference"] if retrieved else "none"
        top_score = retrieved[0]["score"] if retrieved else 0.0
        log_stage(
            "Brain",
            "Step 1: Knowledge/Retriever",
            f'Query: "{search_query}" -> Top match: "{top_ref}" | Score: {top_score:.3f} ({rag_engine.mode}, docs={len(retrieved)}) [{rag_ms / 1000:.3f}s]',
        )

        # Only attach source chips for genuinely relevant matches
        sources = [
            {"sub_topic": d["sub_topic"], "reference": d["legal_reference"]}
            for d in retrieved[:RAG_TOP_K]
            if d.get("score", 0.0) >= RAG_MIN_SCORE
        ]

        yield _sse_event("meta", {
            "request_id": request_id,
            "sources": sources,
            "rag_mode": rag_engine.mode,
        })

        first_token_logged = False
        t_llm_wait = time.perf_counter()

        try:
            for evt in llm_service.generate_stream(msg, history, retrieved):
                if evt["type"] == "token":
                    if not first_token_logged:
                        first_token_logged = True
                        first_tok_s = time.perf_counter() - t_llm_wait
                        log_stage("Brain", "Step 2: Gemma Model", f"First token streaming [{first_tok_s:.3f}s]")
                    final_reply += evt["text"]
                    yield _sse_event("token", {"text": evt["text"]})
                elif evt["type"] == "done":
                    final_reply = evt["reply"]
                    engine = evt["engine"]
                    model_load_ms = evt["model_load_ms"]
                    ttft_ms = evt["ttft_ms"]
                    generation_ms = evt["generation_ms"]

            if final_reply:
                history.append({"role": "user", "content": msg})
                history.append({"role": "assistant", "content": final_reply})
                if len(history) > 20:
                    user_histories[uid] = history[-20:]

            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_step(f"🤖 Agent : {final_reply.replace(chr(10), ' ')}")
            log_stage(
                "Pipeline",
                "Step 3: Turn Done",
                f"Total latency: {total_ms / 1000:.3f}s | RAG: {rag_ms / 1000:.3f}s | "
                f"First token: {ttft_ms / 1000:.3f}s | LLM Gen: {generation_ms / 1000:.3f}s | Source: {engine}",
            )
            yield _sse_event("done", {
                "request_id": request_id,
                "engine": engine,
                "sources": sources,
                "follow_ups": follow_ups,
            })
        except GeneratorExit:
            status = "cancelled"
            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_stage("Pipeline", "Step 3: Cancelled", f"Client stopped generation after {total_ms / 1000:.3f}s")
            raise
        except Exception as exc:
            status = "error"
            error_msg = str(exc)
            log_stage("Pipeline", "Step 3: Error", error_msg)
            yield _sse_event("error", {"detail": error_msg})
        finally:
            total_ms = (time.perf_counter() - t_total) * 1000.0
            log_chat_pipeline({
                "request_id": request_id,
                "endpoint": "/api/chat/stream",
                "user_id": uid,
                "query": msg,
                "rewritten_query": search_query,
                "rag_mode": rag_engine.mode,
                "retrieved_count": len(retrieved),
                "top_score": retrieved[0]["score"] if retrieved else None,
                "top_reference": retrieved[0]["legal_reference"] if retrieved else "",
                "engine": engine or "unknown",
                "status": status,
                "rewrite_ms": rewrite_ms,
                "rag_retrieval_ms": rag_ms,
                "model_load_ms": model_load_ms,
                "ttft_ms": ttft_ms,
                "llm_generation_ms": generation_ms,
                "total_ms": total_ms,
                "response_chars": len(final_reply),
                "error": error_msg,
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat/clear")
def api_clear_chat(authorization: str | None = Header(default=None)):
    user = get_session_user(_extract_token(authorization))
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user_histories[user["user_id"]] = []
    return {"status": "cleared"}
