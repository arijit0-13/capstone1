import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

INDEX_DIR = "./health_faiss_index"
PDF_DIR = "./pdfs"

def ingest_pdf():
    """Load PDFs, split, embed, and store FAISS index once."""
    os.makedirs(PDF_DIR, exist_ok=True)

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        raise ValueError("❌ No PDF files found in ./pdfs folder.")

    all_docs = []
    for file in pdf_files:
        loader = PyPDFLoader(os.path.join(PDF_DIR, file))
        all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)

    print(f"📄 Total chunks created: {len(chunks)}")

    embedding = OllamaEmbeddings(model="mistral")

    vectordb = FAISS.from_documents(chunks, embedding)
    vectordb.save_local(INDEX_DIR)
    print(f"✅ Saved FAISS index at {INDEX_DIR}")
