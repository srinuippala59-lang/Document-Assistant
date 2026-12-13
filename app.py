"""Streamlit UI for the modular document RAG chatbot."""
import os
import streamlit as st
from dotenv import load_dotenv

from loader import load_file_bytes
from chunking import split_documents
from embeded import get_embeddings
from vector_store import create_vector_store, save_vector_store, load_vector_store
from retrieval_pipeline import answer_question

load_dotenv()
st.set_page_config(page_title="Document RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 Document RAG Chatbot")
st.write(
    "Upload PDF, DOCX, or TXT files. The app chunks and embeds the content, "
    "stores it in FAISS, and answers questions using retrieved document context."
)

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

with st.sidebar:
    st.header("Document ingestion")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Chunk size", 300, 1500, 900, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 300, 150, 25)
    top_k = st.slider("Retrieved chunks (top-k)", 1, 10, 4)
    model_name = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    )
    process = st.button("Process and index", type="primary", use_container_width=True)
    load_saved = st.button("Load saved FAISS index", use_container_width=True)
    st.caption("The embedding model runs locally. Groq receives the question and retrieved text.")

if process:
    if not uploaded_files:
        st.warning("Please upload at least one document.")
    else:
        try:
            with st.spinner("Loading, chunking, embedding, and indexing documents..."):
                documents = []
                names = []
                for uploaded in uploaded_files:
                    documents.extend(load_file_bytes(uploaded.name, uploaded.getvalue()))
                    names.append(uploaded.name)

                chunks = split_documents(
                    documents,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                embeddings = get_embeddings()
                store = create_vector_store(chunks, embeddings)
                save_vector_store(store)

                st.session_state.vector_store = store
                st.session_state.indexed_files = names
                st.session_state.messages = []
            st.success(
                f"Indexed {len(chunks)} chunks from {len(names)} document(s). "
                "The FAISS index was saved to ./faiss_index."
            )
        except Exception as exc:
            st.error(f"Document processing failed: {exc}")

if load_saved:
    try:
        with st.spinner("Loading saved FAISS index..."):
            st.session_state.vector_store = load_vector_store()
        st.success("Saved FAISS index loaded.")
    except Exception as exc:
        st.error(str(exc))

if st.session_state.vector_store is not None:
    if st.session_state.indexed_files:
        st.caption("Indexed files: " + ", ".join(st.session_state.indexed_files))
    else:
        st.caption("Using the saved FAISS index.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved context"):
                for source in message["sources"]:
                    st.markdown(
                        f"**[{source['label']}] {source['source']} — {source['location']}**"
                    )
                    st.write(source["content"])

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.vector_store is None,
)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving relevant chunks and generating a grounded answer..."):
                answer, sources = answer_question(
                    st.session_state.vector_store,
                    question,
                    model_name=model_name,
                    k=top_k,
                )
            st.markdown(answer)
            if sources:
                with st.expander("Retrieved context"):
                    for source in sources:
                        st.markdown(
                            f"**[{source['label']}] {source['source']} — {source['location']}**"
                        )
                        st.write(source["content"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
        except Exception as exc:
            error = f"Answer generation failed: {exc}"
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error})
