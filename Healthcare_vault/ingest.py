"""
ingest.py
---------
Ingest HIPAA PDF files → split → embed (Ollama) → store in FAISS.
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

INDEX_DIR = "health_index"
DATA_DIR = "data"

def ingest_pdf(file_path: str):
    """Load and embed a PDF into FAISS index."""
    print(f"📄 Ingesting {file_path} ...")

    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Local Ollama embeddings
    embedding = OllamaEmbeddings(model="nomic-embed-text")

    # Create or update FAISS index
    if os.path.exists(INDEX_DIR):
        print("🔁 Merging with existing FAISS index...")
        vectordb = FAISS.load_local(INDEX_DIR, embedding, allow_dangerous_deserialization=True)
        vectordb.add_documents(chunks)
        vectordb.save_local(INDEX_DIR)
    else:
        vectordb = FAISS.from_documents(chunks, embedding)
        vectordb.save_local(INDEX_DIR)

    print(f"✅ PDF processed and stored in {INDEX_DIR}")

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for f in os.listdir(DATA_DIR):
        if f.lower().endswith(".pdf"):
            ingest_pdf(os.path.join(DATA_DIR, f))
