"""Load supported user documents into LangChain Document objects."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_file_bytes(filename: str, content: bytes):
    """Write uploaded bytes to a temporary file, then load it with LangChain."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported types: PDF, DOCX, TXT."
        )

    temp_path = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(content)
            temp_path = temp.name

        if suffix == ".pdf":
            documents = PyPDFLoader(temp_path).load()
        elif suffix == ".docx":
            documents = Docx2txtLoader(temp_path).load()
        else:
            documents = TextLoader(temp_path, encoding="utf-8").load()

        for document in documents:
            document.metadata["source"] = Path(filename).name

        if not any(document.page_content.strip() for document in documents):
            raise ValueError(
                f"No readable text found in '{filename}'. "
                "If this is a scanned PDF, run OCR first."
            )
        return documents
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
