"""Shared configuration, retrieval, and answer generation for the RAG system."""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT / "vectordb"
COLLECTION = "papers"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
SIM_THRESHOLD = 0.35

REFUSAL = "I don't have that information."

PAPER_TITLES = {
    "Physical AI.pdf": "Physical AI",
    "LLM Agent Security.pdf": "LLM Agent Security",
    "Rethinking software engineering in the era of foundation models.pdf": (
        "Rethinking Software Engineering in the Era of Foundation Models"
    ),
}

SYSTEM_PROMPT = f"""You are a research assistant that answers questions about exactly three papers:
1. "Physical AI"
2. "LLM Agent Security"
3. "Rethinking Software Engineering in the Era of Foundation Models"

Rules:
- Use ONLY the context passages provided in the user message. Do not use outside knowledge.
- Every factual sentence must end with a citation in the form (Paper title, p. N), using the
  paper and page shown in the label of the passage you used.
- You may include a short direct quote (under 25 words) in quotation marks when it helps.
- If the passages do not contain the answer, reply with exactly: {REFUSAL}
- If the question is not about these papers (general knowledge, coding help, chit-chat,
  personal advice, etc.), reply with exactly: {REFUSAL}
- Be concise: 2-6 sentences unless the question asks for a list."""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer using only the passages above, citing (Paper title, p. N) for every claim."""


def paper_title(source: str) -> str:
    return PAPER_TITLES.get(source, Path(source).stem)


@lru_cache(maxsize=1)
def load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    vectors = load_embedder().encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.tolist()


@lru_cache(maxsize=1)
def get_client():
    import chromadb

    return chromadb.PersistentClient(path=str(DB_DIR))


def get_collection(reset: bool = False):
    client = get_client()
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def index_exists() -> bool:
    if not DB_DIR.exists():
        return False
    try:
        return get_collection().count() > 0
    except Exception:
        return False


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    result = get_collection().query(
        query_embeddings=embed([query]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for chunk_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": meta["source"],
                "page": int(meta["page"]),
                "score": 1.0 - float(dist),
            }
        )
    return hits


def build_prompt(query: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{paper_title(h['source'])}, p. {h['page']}]\n{h['text']}" for h in hits
    )
    return USER_TEMPLATE.format(context=context, question=query)


@lru_cache(maxsize=1)
def get_llm():
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set in .env")
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)


def generate(query: str, hits: list[dict]) -> str:
    response = get_llm().chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, hits)},
        ],
    )
    return response.choices[0].message.content.strip()


def answer(query: str, k: int = TOP_K, threshold: float = SIM_THRESHOLD) -> dict:
    hits = retrieve(query, k)
    best = max((h["score"] for h in hits), default=0.0)
    if best < threshold:
        return {"answer": REFUSAL, "hits": hits, "best_score": best, "refused": True}
    return {
        "answer": generate(query, hits),
        "hits": hits,
        "best_score": best,
        "refused": False,
    }
