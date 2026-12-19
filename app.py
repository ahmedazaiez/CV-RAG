"""Streamlit frontend for the CV RAG project. Run with: streamlit run app.py"""
import os

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

import config
from ask import retrieve, build_prompt, generate  # reuse the existing pipeline

st.set_page_config(page_title="CV RAG", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_model():
    return SentenceTransformer(config.EMBED_MODEL)


@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    return client.get_collection(config.COLLECTION)


def render_sources(hits):
    with st.expander(f"Sources ({len(hits)} chunks retrieved)"):
        for i, h in enumerate(hits, 1):
            score = 1 - h["distance"]
            st.markdown(f"**[{i}]** chunk {h['meta']['chunk']} · similarity {score:.3f}")
            st.caption(h["text"])


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks retrieved (top-k)", 1, 11, config.TOP_K)
    st.caption(f"Embeddings: {config.EMBED_MODEL}")
    st.caption(f"LLM: {config.LLM_MODEL}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Page ----------
st.title("📄 Ask my CV")
st.caption("Tip: mention the person's name in your question (e.g. 'Ahmed') for better retrieval.")

try:
    model = load_model()
    col = load_collection()
except Exception as e:
    st.error(f"Could not open the vector store. Run `python ingest.py` first.\n\n{e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            render_sources(msg["hits"])

# New question
if question := st.chat_input("Ask something about the CV..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the CV..."):
            hits = retrieve(question, model, col, k=top_k)

        if not os.getenv("GROQ_API_KEY"):
            answer = "No `GROQ_API_KEY` found in `.env`, so I can only show the retrieved chunks."
        else:
            with st.spinner("Generating answer..."):
                try:
                    answer = generate(build_prompt(question, hits))
                except Exception as e:
                    answer = f"Generation failed: {e}"

        st.markdown(answer)
        render_sources(hits)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "hits": hits}
    )