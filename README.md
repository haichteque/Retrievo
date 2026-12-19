![cover](demo/images/answer-with-sources.jpg)

# 📚 Retrievo - Ask Questions About Any PDF, With Page Citations

> A retrieval-augmented generation (RAG) app. Upload any PDFs, ask questions in plain language, and get answers that cite the document and page they came from. Off-topic questions are refused instead of guessed at.

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)]()
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)]()
[![ChromaDB](https://img.shields.io/badge/vector%20db-ChromaDB-orange)]()
[![Sentence Transformers](https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-blueviolet)]()
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-6467F2)]()
[![Local Embeddings](https://img.shields.io/badge/embeddings-run%20locally-success)]()
[![Page Citations](https://img.shields.io/badge/answers-page%20cited-success)]()

---

## 📥 How to Install & Run

### Prerequisites
- Python 3.10 or newer
- An [OpenRouter](https://openrouter.ai) API key (used only to generate answers)
- Internet access on the first run (downloads the ~90 MB embedding model)

### Quick start

```bash
# 1. Clone the repository
git clone https://github.com/haichteque/genai-assi3.git
cd genai-assi3

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your environment
copy .env.example .env            # macOS/Linux: cp .env.example .env
# then open .env and set OPENROUTER_API_KEY

# 5. Start the app
python -m streamlit run app.py
```

Open http://localhost:8501, upload your PDFs in the sidebar, and start asking questions.

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for the step-by-step guide.

### Environment variables

| Variable | Default | Purpose |
|:---|:---|:---|
| `OPENROUTER_API_KEY` | *(required)* | Key used to call the LLM |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | Any chat model available on OpenRouter |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (Hugging Face id or local folder) |

---

## 💡 Why Retrievo?

Plain chat models answer from memory and can invent plausible-sounding facts. This app answers **only** from the documents you give it, and shows its evidence.

- **Works with any PDF**: Upload one file or many. Documents are parsed, chunked, embedded and indexed the moment they are uploaded. No notebook or setup step.
- **Every claim is cited**: Answers end with `(Document title, p. N)` and the **Sources** panel shows the exact chunks and similarity scores that were used.
- **Refuses instead of guessing**: If the best match falls below a similarity threshold, the app replies `I don't have that information.` without calling the LLM at all.
- **Embeddings stay on your machine**: Text is embedded locally. Only the few retrieved passages and your question are sent to the LLM.
- **Persistent library**: The index is saved to disk, so your documents are still there next time.

---

## 🎬 Demo

![demo](demo/images/demo.gif)

*Upload a PDF, ask a question and get a page-cited answer, then ask something off-topic and get a refusal.*

---

## 🖼️ Interface Showcase

| Empty State | Document Library |
|:---:|:---:|
| ![Empty state](demo/images/empty-state.jpg) | ![Document library](demo/images/documents-library.jpg) |
| *Starts empty and asks you to upload a PDF* | *Each indexed PDF with its chunk count, a checkbox to include it in searches, and a remove button* |

| Cited Answer with Sources | Out-of-Scope Refusal |
|:---:|:---:|
| ![Cited answer](demo/images/answer-with-sources.jpg) | ![Refusal](demo/images/out-of-scope-refusal.jpg) |
| *Answer with `(Document, p. N)` citations and an expandable list of retrieved chunks* | *"What is the capital of France?" scores 0.105, below the 0.35 threshold, so it is refused* |

---

## 🚀 Features

### 📄 Bring Your Own Documents
- **Multi-file upload**: Drag in several PDFs at once (up to 200 MB each).
- **Duplicate detection**: Files are hashed by content, so uploading the same PDF twice (even under a different name) does not index it twice.
- **Per-document control**: Tick or untick documents to choose what is searched, remove a single document, or clear the whole library.
- **Scanned PDFs**: Pages with almost no text fall back to OCR when the optional extras are installed.

### 🔎 Grounded Retrieval
- **Semantic search**: Questions and chunks are embedded with `all-MiniLM-L6-v2` and matched by cosine similarity in ChromaDB.
- **Page-accurate chunks**: Chunks never cross a page boundary, so every chunk has exactly one page reference.
- **Document filtering**: Retrieval can be restricted to the documents you selected.

### 🛡️ Built-in Guardrails
- **Similarity threshold**: Weak matches are refused before the LLM is called.
- **Strict prompt**: The model may only use the retrieved passages, must cite each claim, and must refuse when the passages do not contain the answer.

---

## 🛠️ Pipeline & Architecture

```mermaid
flowchart TD
    UP["Upload PDF"] --> HASH{"Already indexed?\n(content hash)"}
    HASH -- "Yes" --> SKIP["Skip (duplicate)"]
    HASH -- "No" --> EXT["Extract text per page\n(pypdfium2, OCR fallback)"]
    EXT --> CHK["Chunk within each page\n1000 chars, 200 overlap"]
    CHK --> EMB["Embed chunks\n(all-MiniLM-L6-v2, local)"]
    EMB --> DB[("ChromaDB\nvectordb/")]

    Q["User question"] --> QE["Embed question"]
    QE --> RET["Retrieve top-4 chunks\n(cosine similarity)"]
    DB --> RET
    RET --> THR{"Best score ≥ 0.35?"}
    THR -- "No" --> REF["I don't have that information."]
    THR -- "Yes" --> LLM["LLM answers from passages only\n(OpenRouter, temperature 0)"]
    LLM --> ANS["Answer with (Document, p. N) citations"]
```

### Default settings

| Setting | Value |
|:---|:---|
| Text extraction | `pypdfium2`, page by page |
| Chunk size / overlap | 1000 / 200 characters |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalized) |
| Vector database | ChromaDB `PersistentClient`, cosine space |
| Retrieved chunks (k) | 4 |
| Similarity threshold | 0.35 |
| LLM | `openai/gpt-4o-mini` via OpenRouter, temperature 0 |

All of these are constants at the top of `rag_core.py`.

---

## 📊 Retrieval Quality

Measured on the original assignment set: 14 hand-labelled questions across three research papers. A retrieved chunk counts as relevant if its (document, page) is in the labelled answer set.

| Metric | Value |
|:---|:---:|
| precision@1 | 0.714 |
| precision@3 | 0.738 |
| precision@5 | 0.643 |

The 0.35 threshold sits between the lowest in-scope top-1 score (0.456) and the highest out-of-scope one (0.245). It was tuned on those three papers, so adjust `SIM_THRESHOLD` if you use very different kinds of documents. The evaluation questions are in `eval_questions.json` and are run from `ingest.ipynb`.

---

## 🧰 Tech Stack

| Technology | Purpose |
|:---|:---|
| [Streamlit](https://streamlit.io/) | Web UI: uploads, document library, Q&A |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | PDF text extraction that keeps word spacing and reads two-column pages in order |
| [Sentence Transformers](https://www.sbert.net/) | Local embeddings with `all-MiniLM-L6-v2` |
| [ChromaDB](https://www.trychroma.com/) | Persistent vector store with cosine search and metadata filtering |
| [OpenRouter](https://openrouter.ai/) | Access to the answer-generation LLM through an OpenAI-compatible API |

---

## 🗂️ Project Structure

```text
genai-assi3/
├── app.py               # Streamlit UI (upload, library, Q&A)
├── rag_core.py          # Extraction, chunking, indexing, retrieval, generation
├── ingest.ipynb         # Batch indexing and retrieval evaluation
├── eval_questions.json  # Hand-labelled evaluation questions
├── requirements.txt
├── .env.example
├── HOW_TO_RUN.md
├── demo/images/         # README screenshots
└── vectordb/            # Created on first upload (git-ignored)
```

---

## 🔧 Using It as a Library

`rag_core.py` can be used without the UI:

```python
import rag_core as rc

rc.add_pdf("my-document.pdf")            # parse, chunk, embed, index
result = rc.answer("What does it say about X?")

print(result["answer"])                  # cited answer, or the refusal text
for hit in result["hits"]:               # retrieved chunks
    print(hit["source"], hit["page"], hit["score"])

rc.list_documents()                      # [{"doc_id", "name", "chunks"}, ...]
rc.remove_document(doc_id)               # drop one document
```

---

## ⚠️ Limitations

- Scanned PDFs need the optional OCR extras (`pytesseract`, `pdf2image`, plus the Tesseract and Poppler binaries). Without them such a file is reported as having no extractable text.
- Answers are only as good as the retrieved chunks. Tables and figures are not interpreted, only text.
- The embedding model is small and English-focused. Documents in other languages may retrieve poorly.
- If you add documents to `vectordb/` from a separate process while the app is running, restart the app. The running app keeps its own cached view of the index. Uploading through the app does not have this problem.

---

## 👥 Credits

Built for Generative AI Assignment #3 (Retrieval-Augmented Generation) and then generalized from three fixed papers to arbitrary uploaded PDFs.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
