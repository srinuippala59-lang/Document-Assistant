# Modular RAG Chatbot — LangChain, Groq, FAISS

A small document-grounded RAG chatbot. Users upload PDF, DOCX, or TXT files; the app extracts and chunks the text, creates local embeddings, stores them in FAISS, retrieves relevant chunks for each query, and asks Groq to answer using only those chunks.

## Project structure

```text
modular_rag_pipeline/
├── loader.py              # Load PDF, DOCX, TXT files
├── chunking.py            # Split documents into overlapping chunks
├── embeded.py             # Create local embedding model
├── vector_store.py        # Build, save, and load FAISS indexes
├── retrieval_pipeline.py  # Retrieve chunks and generate grounded answers
├── app.py                 # Streamlit upload + chat UI
├── .env                   # Groq key and model settings (keep private)
├── requirements.txt        # pip dependencies
├── requirements.py         # Dependency list in Python form
└── README.md               # Setup and usage guide
```

> `embeded.py` is spelled as requested. The conventional spelling is `embedded.py`; if you rename it, update the import in `vector_store.py` and `app.py`.

## Architecture

1. `loader.py`: extracts text and metadata from uploaded documents.
2. `chunking.py`: creates overlapping text chunks with start-index metadata.
3. `embeded.py`: creates embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`.
4. `vector_store.py`: creates a FAISS index and persists it to `faiss_index/`.
5. `retrieval_pipeline.py`: retrieves the top-k similar chunks and passes only those chunks to the Groq model.
6. `app.py`: provides the Streamlit document upload and chat interface.

## Requirements

- Python 3.10 or 3.11 recommended.
- A Groq API key from https://console.groq.com/keys.
- Internet access for Groq requests and first-time embedding model download.

## Setup on Windows / VS Code

Open PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open `.env` and replace the placeholder with your actual Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=llama-3.3-70b-versatile
```

Do not share `.env` or commit it to source control.

## Run

```powershell
streamlit run app.py
```

Use the local URL shown in the terminal, normally `http://localhost:8501`.

## Usage

1. Upload one or more PDF, DOCX, or TXT documents in the sidebar.
2. Adjust chunk size and overlap if needed.
3. Select **Process and index**.
4. Ask a question in the chat box.
5. Inspect **Retrieved context** to see the source chunks used to form the answer.
6. To reuse a saved index after restarting, select **Load saved FAISS index**.

## Important behavior and limitations

- The app persists a local FAISS index under `faiss_index/`. Reprocessing creates a replacement index; it does not merge new documents into the previous one.
- The index includes LangChain's local pickle metadata. `allow_dangerous_deserialization=True` is used when loading it. Load only indexes you created and trust.
- The current retrieval uses top-k similarity and does not yet use a similarity score threshold. If retrieved chunks are irrelevant, the model may still try to answer; the prompt tells it to abstain, but no prompt can guarantee zero hallucinations.
- Scanned PDFs require OCR before their contents are searchable.
- The first embedding-model initialization downloads model files and may take a while.
- Groq receives the question and retrieved text for generation; document embeddings are computed locally.
- This is a learning/demo implementation. Production deployment should add authentication, file-size limits, upload validation, index isolation per user, logging, monitoring, and RAG evaluation.
