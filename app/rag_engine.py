import os
import csv
import math
import re
from collections import Counter
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def _resolve_path(path_value: str) -> str:
    return path_value if os.path.isabs(path_value) else os.path.join(BASE_DIR, path_value)


CSV_PATH = _resolve_path(os.getenv("RAG_CSV_PATH", "data/indian_consumer_rights_rag_200.csv"))
CHROMA_DIR = _resolve_path(os.getenv("RAG_CHROMA_DIR", "data/chroma_db"))
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME = os.getenv("RAG_COLLECTION_NAME", "indian_consumer_rights")
DEFAULT_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.30"))

FOLLOW_UP_WORDS = {
    "more", "further", "details", "explain", "elaborate", "clarify", "again", "continue",
}

FOLLOW_UP_PREFIXES = (
    "what about", "how about", "and what", "and how", "can you explain",
    "tell me more", "explain more", "say it", "in points", "point by point",
    "step by step", "why did", "why is", "what else", "anything else",
)


class ConsumerRAGEngine:
    """
    Vector search engine over indian_consumer_rights_rag_200.csv.
    Uses ChromaDB + SentenceTransformers if installed; falls back cleanly
    to lightweight TF-IDF cosine similarity so the app works immediately on 8 GB RAM.
    """

    def __init__(self, csv_path: str = CSV_PATH, chroma_dir: str = CHROMA_DIR, min_score: float = DEFAULT_MIN_SCORE):
        self.csv_path = csv_path
        self.chroma_dir = chroma_dir
        self.min_score = min_score
        self.rows = []
        self.mode = "tfidf"
        self.collection = None
        self.idf = {}
        self.doc_vectors = []
        self._load_csv()
        self._init_index()

    def _load_csv(self):
        if not os.path.exists(self.csv_path):
            print(f"[RAG] Warning: CSV not found at {self.csv_path}")
            return
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.rows = list(reader)

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _init_index(self):
        if not self.rows:
            return
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            os.makedirs(self.chroma_dir, exist_ok=True)
            client = chromadb.PersistentClient(path=self.chroma_dir)
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=EMBEDDING_MODEL
            )
            self.collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=ef,
            )
            if self.collection.count() == 0:
                self.collection.add(
                    ids=[r["id"] for r in self.rows],
                    documents=[r["search_text"] for r in self.rows],
                    metadatas=[
                        {
                            "category": r["category"],
                            "sub_topic": r["sub_topic"],
                            "question": r["question"],
                            "answer": r["answer"],
                            "legal_reference": r["legal_reference"],
                        }
                        for r in self.rows
                    ],
                )
            self.mode = "chromadb"
            print(f"[RAG] Loaded {self.collection.count()} records from persistent ChromaDB at {self.chroma_dir} (all-MiniLM-L6-v2).")
        except Exception as exc:
            print(f"[RAG] ChromaDB/SentenceTransformers unavailable ({exc}). Using lightweight TF-IDF fallback.")
            self._build_tfidf()

    def _build_tfidf(self):
        N = len(self.rows)
        df_counts = Counter()
        tokenized_docs = []
        for r in self.rows:
            tokens = self._tokenize(r["search_text"])
            tokenized_docs.append(tokens)
            for tok in set(tokens):
                df_counts[tok] += 1

        self.idf = {tok: math.log((N + 1) / (df + 1)) + 1.0 for tok, df in df_counts.items()}
        self.doc_vectors = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            vec = {tok: (cnt / len(tokens)) * self.idf[tok] for tok, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vectors.append((vec, norm))
        self.mode = "tfidf"

    def rewrite_query_with_history(self, user_msg: str, history: list[dict]) -> str:
        """Context-aware query rewriter only for short/true follow-ups (avoids mixing unrelated topics)."""
        if not history:
            return user_msg
        lowered = user_msg.strip().lower()
        token_list = self._tokenize(user_msg)
        token_set = set(token_list)

        is_short = len(token_list) <= 6
        starts_as_followup = lowered.startswith(FOLLOW_UP_PREFIXES)
        has_pronoun_followup = len(token_list) <= 12 and bool(token_set.intersection(FOLLOW_UP_WORDS))

        if is_short or starts_as_followup or has_pronoun_followup:
            last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            if last_user and last_user.strip().lower() != lowered:
                return f"{last_user} {user_msg}"
        return user_msg

    def search(self, query: str, top_k: int = 3, min_score: float | None = None) -> list[dict]:
        if not self.rows:
            return []

        threshold = self.min_score if min_score is None else float(min_score)

        if self.mode == "chromadb" and self.collection is not None:
            res = self.collection.query(query_texts=[query], n_results=top_k)
            results = []
            for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
                score = round(max(0.0, 1.0 - dist), 3)
                if score >= threshold:
                    results.append({**meta, "score": score})
            return results

        # TF-IDF cosine similarity fallback
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        q_vec = {tok: (cnt / len(q_tokens)) * self.idf.get(tok, 0.0) for tok, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored = []
        for idx, (d_vec, d_norm) in enumerate(self.doc_vectors):
            dot = sum(val * d_vec.get(tok, 0.0) for tok, val in q_vec.items())
            sim = dot / (q_norm * d_norm)
            if sim >= threshold:
                scored.append((sim, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sim, idx in scored[:top_k]:
            r = self.rows[idx]
            results.append({
                "category": r["category"],
                "sub_topic": r["sub_topic"],
                "question": r["question"],
                "answer": r["answer"],
                "legal_reference": r["legal_reference"],
                "score": round(sim, 3),
            })
        return results
