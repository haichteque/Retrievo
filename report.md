# Generative AI Assignment #3: Retrieval-Augmented Generation

**Team:** Huzaifa Tahir (23i-0088), GenAI Section A

## System overview

The system answers questions about three research papers: *Physical AI: Evolution, Progress, Challenges, and Prospects* (19 pages), *The Emerged Security and Privacy of LLM Agent: A Survey with Case Studies* (36 pages), and *Rethinking Software Engineering in the Foundation Model Era* (17 pages).

`ingest.ipynb` extracts text page by page, chunks it, embeds the chunks, and persists them to a local Chroma vector database. It also evaluates retrieval. `app.py` is a Streamlit interface that embeds the question, retrieves the most similar chunks, and asks the LLM for an answer that cites pages.

## Settings

| Setting | Value |
|---|---|
| Text extraction | `pypdfium2`, page by page (OCR fallback for pages with fewer than 50 characters) |
| Chunk size / overlap | 1000 / 200 characters, chunked within each page |
| Chunks indexed | 434 (Security 186, Rethinking SE 145, Physical AI 103) |
| Metadata per chunk | source file, page number (1-based) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalized), loaded from `models/all-MiniLM-L6-v2` |
| Vector database | Chroma `PersistentClient` (`vectordb/`), cosine space |
| LLM | `nvidia/nemotron-3.5-super-vl:free` via OpenRouter, temperature 0 |
| k (retrieved chunks) | 4 |
| Similarity threshold | 0.35 |

**Why these settings.** About 1,000 characters (roughly 200 tokens) holds one paragraph-level idea and stays well inside MiniLM's 256-token input limit. The 200-character overlap keeps sentences that straddle a chunk boundary retrievable. Chunking inside each page guarantees every chunk has exactly one page reference. `pypdfium2` was chosen over `pdfplumber` because `pdfplumber` dropped the spaces between words in two of the papers and interleaved the two text columns in *Physical AI*.

**Precautions.** If the best cosine similarity is below the threshold, the app replies "I don't have that information." without calling the LLM. The system prompt also restricts answers to the retrieved passages and tells the model to refuse questions outside the three papers. Section 6 of the notebook compared 14 in-scope questions (lowest top-1 score 0.456) with 6 out-of-scope questions (highest top-1 score 0.245). The midpoint rounds to 0.35, so `SIM_THRESHOLD` was left at 0.35. "What is the capital of France?" scored 0.105 and was refused.

## Retrieval evaluation

The evaluation set has 14 hand-labelled questions (`eval_questions.json`), spread across the three papers, each with the pages that answer it. A retrieved chunk is relevant if its (paper, page) is in that question's labelled set.

| Metric | Value |
|---|---|
| precision@1 | 0.714 |
| precision@3 | 0.738 |
| precision@5 | 0.643 |

## Example Q&A

**Example 1.** What is knowledge poisoning and how do attackers use it against LLM agents?

The answer cites LLM Agent Security, pages 14, 3, and 15. The top retrieved chunk is page 15 at similarity 0.724.

![Knowledge poisoning answer with page citations and sources](screenshots/qa1-knowledge-poisoning.png)

**Example 2.** What is the difference between NVIDIA Cosmos and the Newton physics engine?

The answer cites Physical AI, page 11. The top retrieved chunk is page 11 at similarity 0.456.

![Cosmos and Newton answer with page citations and sources](screenshots/qa2-cosmos-newton.png)

## Prompts

The full system prompt, inference template, and these example runs are in `prompt_log.txt`.
