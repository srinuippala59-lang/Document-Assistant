"""Build, save, and load a FAISS vector store."""
from pathlib import Path
from langchain_community.vectorstores import FAISS
from embeded import get_embeddings

DEFAULT_INDEX_PATH = Path("faiss_index")


def create_vector_store(chunks, embeddings=None):
    if not chunks:
        raise ValueError("Cannot create a FAISS index without document chunks.")
    embeddings = embeddings or get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def save_vector_store(vector_store, index_path=DEFAULT_INDEX_PATH):
    """Persist a FAISS index locally."""
    index_path = Path(index_path)
    index_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_path))


def load_vector_store(index_path=DEFAULT_INDEX_PATH, embeddings=None):
    """Load a trusted local FAISS index.

    allow_dangerous_deserialization=True is needed by LangChain because its local
    metadata uses pickle. Only load index files that you created and trust.
    """
    index_path = Path(index_path)
    if not (index_path / "index.faiss").exists():
        raise FileNotFoundError(
            f"No saved FAISS index found at '{index_path}'. Process documents first."
        )
    embeddings = embeddings or get_embeddings()
    return FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
