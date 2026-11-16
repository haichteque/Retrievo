"""Streamlit UI for the research-paper RAG system. Run with: streamlit run app.py"""

import streamlit as st

import rag_core as rc

st.set_page_config(page_title="Research Paper Q&A", page_icon=None, layout="centered")
st.title("Research Paper Q&A")
st.caption(
    "Answers questions about: " + "; ".join(rc.PAPER_TITLES.values()) + ". "
    "Every answer cites the paper and page it came from."
)

if not rc.index_exists():
    st.error("No vector index found in `vectordb/`. Run `ingest.ipynb` first to build it.")
    st.stop()


@st.cache_resource(show_spinner="Loading embedding model...")
def warm_up():
    rc.load_embedder()
    return rc.get_collection().count()


chunk_count = warm_up()

with st.form("ask"):
    question = st.text_input("Your question", placeholder="e.g. What is knowledge poisoning in LLM agents?")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Please type a question.")
        st.stop()

    with st.spinner("Retrieving and answering..."):
        try:
            result = rc.answer(question.strip())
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
            f"(threshold {rc.SIM_THRESHOLD}, best {result['best_score']:.3f}, "
            f"{chunk_count} chunks indexed)."
        )
        for i, h in enumerate(result["hits"], start=1):
            st.markdown(
                f"**{i}. {rc.paper_title(h['source'])}, p. {h['page']}** "
                f"(similarity {h['score']:.3f})"
            )
            excerpt = h["text"][:300] + ("..." if len(h["text"]) > 300 else "")
            st.markdown(f"> {excerpt}")

with st.sidebar:
    st.header("Settings")
    st.write(f"Embedding model: `{rc.EMBED_MODEL}`")
    st.write(f"LLM: `{rc.LLM_MODEL}` via OpenRouter")
    st.write(f"Chunks: {rc.CHUNK_SIZE} chars, {rc.CHUNK_OVERLAP} overlap")
    st.write(f"k = {rc.TOP_K}, threshold = {rc.SIM_THRESHOLD}")
