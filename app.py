"""Streamlit UI for the general-purpose PDF RAG. Run with: streamlit run app.py"""

import tempfile
from pathlib import Path

import streamlit as st

import rag_core as rc

st.set_page_config(page_title="Retrievo", page_icon=None, layout="centered")
st.title("Retrievo")
st.caption("Upload any PDFs, then ask questions. Every answer cites the document and page it came from.")


@st.cache_resource(show_spinner="Loading embedding model...")
def warm_up():
    rc.load_embedder()
    return True


warm_up()

if "processed" not in st.session_state:
    st.session_state.processed = set()
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# ---------------------------------------------------------------- sidebar: documents
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Add PDFs",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    for up in uploads or []:
        token = (up.name, up.size)
        if token in st.session_state.processed:
            continue
        with st.spinner(f"Indexing {up.name}..."):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "upload.pdf"
                path.write_bytes(up.getvalue())
                try:
                    info = rc.add_pdf(path, name=up.name)
                except Exception as exc:
                    st.error(f"{up.name}: could not read PDF ({exc})")
                    continue
        st.session_state.processed.add(token)
        if info["status"] == "added":
            st.success(f"{up.name}: {info['pages']} pages, {info['chunks']} chunks")
        elif info["status"] == "duplicate":
            st.info(f"{up.name}: already indexed")
        else:
            st.warning(f"{up.name}: no extractable text (scanned? install OCR extras)")

    docs = rc.list_documents()
    if not docs:
        st.caption("No documents yet.")
    selected = []
    for d in docs:
        c1, c2 = st.columns([5, 1])
        if c1.checkbox(f"{d['name']} ({d['chunks']})", value=True, key=f"sel_{d['doc_id']}"):
            selected.append(d["doc_id"])
        if c2.button("✕", key=f"del_{d['doc_id']}", help="Remove from index"):
            rc.remove_document(d["doc_id"])
            st.session_state.processed.clear()
            st.rerun()
    if docs and st.button("Clear all documents"):
        rc.clear_index()
        st.session_state.processed.clear()
        st.session_state.uploader_key += 1
        st.rerun()

    st.divider()
    st.caption(f"Embedding model: `{rc.EMBED_MODEL}`")
    st.caption(f"LLM: `{rc.LLM_MODEL}` via OpenRouter")
    st.caption(f"Chunks: {rc.CHUNK_SIZE} chars, {rc.CHUNK_OVERLAP} overlap")
    st.caption(f"k = {rc.TOP_K}, threshold = {rc.SIM_THRESHOLD}")

# ---------------------------------------------------------------- main: Q&A
if not docs:
    st.info("Upload one or more PDFs in the sidebar to get started.")
    st.stop()
if not selected:
    st.warning("Tick at least one document in the sidebar to search.")
    st.stop()

with st.form("ask"):
    question = st.text_input("Your question", placeholder="Ask something about your documents")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Please type a question.")
        st.stop()

    with st.spinner("Retrieving and answering..."):
        try:
            result = rc.answer(question.strip(), doc_ids=selected)
        except Exception as exc:
            st.error(f"Could not get an answer: {exc}")
            st.stop()

    st.subheader("Answer")
    if result["refused"]:
        st.info(result["answer"])
    else:
        st.markdown(result["answer"])

    with st.expander("Sources (page refs)", expanded=False):
        st.caption(
            f"Top {len(result['hits'])} chunks by cosine similarity "
            f"(threshold {rc.SIM_THRESHOLD}, best {result['best_score']:.3f})."
        )
        for i, h in enumerate(result["hits"], start=1):
            st.markdown(
                f"**{i}. {rc.paper_title(h['source'])}, p. {h['page']}** "
                f"(similarity {h['score']:.3f})"
            )
            excerpt = h["text"][:300] + ("..." if len(h["text"]) > 300 else "")
            st.markdown(f"> {excerpt}")
