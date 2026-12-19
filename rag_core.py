"""Shared configuration, retrieval, and answer generation for the RAG system."""

import hashlib
import os
import re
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

MIN_PAGE_CHARS = 50  # pages with less text than this fall back to OCR (if installed)

SYSTEM_PROMPT = f"""You are a research assistant that answers questions about the user's uploaded
PDF documents. Each context passage is labelled with its document title and page number.

Rules:
- Use ONLY the context passages provided in the user message. Do not use outside knowledge.
- Every factual sentence must end with a citation in the form (Document title, p. N), using the
  document and page shown in the label of the passage you used.
- You may include a short direct quote (under 25 words) in quotation marks when it helps.
- If the passages do not contain the answer, reply with exactly: {REFUSAL}
- If the question is not about the uploaded documents (general knowledge, coding help,
  chit-chat, personal advice, etc.), reply with exactly: {REFUSAL}
- Be concise: 2-6 sentences unless the question asks for a list."""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer using only the passages above, citing (Document title, p. N) for every claim."""


def paper_title(source: str) -> str:
    return Path(source).stem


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


# ---------------------------------------------------------------- ingestion


def clean(text: str) -> str:
    text = re.sub(r"(\w)-\r?\n(\w)", r"\1\2", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def ocr_page(pdf_path: Path, page_number: int) -> str:
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        return ""
    images = convert_from_path(str(pdf_path), first_page=page_number, last_page=page_number, dpi=300)
    return pytesseract.image_to_string(images[0]) if images else ""


def load_pages(pdf_path: Path) -> list[dict]:
    """Extract cleaned text per page (1-based page numbers)."""
    import pypdfium2 as pdfium

    pages = []
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(pdf)):
            text = pdf[i].get_textpage().get_text_range() or ""
            if len(text.strip()) < MIN_PAGE_CHARS:
                text = ocr_page(pdf_path, i + 1) or text
            text = clean(text)
            if text:
                pages.append({"page": i + 1, "text": text})
    finally:
        pdf.close()
    return pages


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def add_pdf(path: str | Path, name: str | None = None) -> dict:
    """Parse, chunk, embed and index one PDF. Same content is never indexed twice.

    Returns {"name", "doc_id", "pages", "chunks", "status"} where status is
    "added", "duplicate" (identical file already indexed) or "empty" (no extractable text).
    """
    path = Path(path)
    name = name or path.name
    doc_id = file_hash(path)
    collection = get_collection()

    if collection.get(where={"doc_id": doc_id}, limit=1)["ids"]:
        return {"name": name, "doc_id": doc_id, "pages": 0, "chunks": 0, "status": "duplicate"}

    pages = load_pages(path)
    chunks = [
        (f"{doc_id}-p{p['page']}-c{i}", text, p["page"])
        for p in pages
        for i, text in enumerate(chunk_text(p["text"]))
    ]
    if not chunks:
        return {"name": name, "doc_id": doc_id, "pages": 0, "chunks": 0, "status": "empty"}

    batch = 128
    for start in range(0, len(chunks), batch):
        part = chunks[start:start + batch]
        collection.add(
            ids=[c[0] for c in part],
            documents=[c[1] for c in part],
            embeddings=embed([c[1] for c in part]),
            metadatas=[{"source": name, "page": c[2], "doc_id": doc_id} for c in part],
        )
    return {"name": name, "doc_id": doc_id, "pages": len(pages), "chunks": len(chunks), "status": "added"}


def list_documents() -> list[dict]:
    """Indexed documents: [{"doc_id", "name", "chunks"}], sorted by name."""
    if not DB_DIR.exists():
        return []
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    docs: dict[str, dict] = {}
    for m in metas:
        d = docs.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "name": m["source"], "chunks": 0})
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["name"].lower())


def remove_document(doc_id: str) -> None:
    get_collection().delete(where={"doc_id": doc_id})


def clear_index() -> None:
    get_collection(reset=True)


# ---------------------------------------------------------------- retrieval


def retrieve(query: str, k: int = TOP_K, doc_ids: list[str] | None = None) -> list[dict]:
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    kwargs = {}
    if doc_ids:
        kwargs["where"] = {"doc_id": {"$in": list(doc_ids)}}
    result = collection.query(
        query_embeddings=embed([query]),
        n_results=min(k, total),
        **kwargs,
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


def answer(
    query: str,
    k: int = TOP_K,
    threshold: float = SIM_THRESHOLD,
    doc_ids: list[str] | None = None,
) -> dict:
    hits = retrieve(query, k, doc_ids)
    best = max((h["score"] for h in hits), default=0.0)
    if best < threshold:
        return {"answer": REFUSAL, "hits": hits, "best_score": best, "refused": True}
    return {
        "answer": generate(query, hits),
        "hits": hits,
        "best_score": best,
        "refused": False,
    }
