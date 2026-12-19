# How to run

A RAG app that answers questions about any PDFs you upload, with the document name and page cited in every answer.

## Prerequisites

- Python 3.10 or newer
- An [OpenRouter](https://openrouter.ai) API key (used for answer generation only)
- Internet access on the first run (downloads the embedding model, about 90 MB)

## 1. Install dependencies

From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Configure `.env`

Copy the example file and edit it:

```powershell
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Set these values in `.env`:

```
OPENROUTER_API_KEY=<your key>
OPENROUTER_MODEL=openai/gpt-4o-mini
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

`.env.example` sets `EMBED_MODEL=models/all-MiniLM-L6-v2`, which is a local folder that does not exist in a fresh clone. Use the Hugging Face id shown above, or the app will fail to load the embedding model.

## 3. Start the app

```powershell
streamlit run app.py
```

Open the URL Streamlit prints (default http://localhost:8501).

## 4. Use it

1. In the sidebar, under **Add PDFs**, upload one or more PDFs. Each is indexed immediately, and the sidebar shows its page and chunk counts.
2. Tick the documents you want to search. All are ticked by default.
3. Type a question and click **Ask**.
4. Open **Sources (page refs)** to see the retrieved chunks, their pages and similarity scores.

Other controls:
- **✕** next to a document removes it from the index.
- **Clear all documents** empties the index.
- Uploading an identical file again is detected and skipped.
- Questions the documents cannot answer, or that are off-topic, return `I don't have that information.`

## Notes

- The index is stored in `vectordb/` and persists between runs. Delete that folder to reset everything.
- Scanned (image-only) PDFs need OCR. Install `pytesseract` and `pdf2image`, plus the Tesseract and Poppler binaries. Without them such a file is reported as having no extractable text.
- Optional batch indexing and retrieval evaluation: open `ingest.ipynb`. It indexes every PDF in the project folder and resets `vectordb/` first. Its evaluation cells were written for the original three papers.
- Tunable settings are in `rag_core.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` and `SIM_THRESHOLD` (the minimum similarity, 0.35 by default, below which a question is refused).
