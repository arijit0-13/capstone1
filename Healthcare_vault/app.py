from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from ingest import ingest_pdf, INDEX_DIR
from lcel_chain import build_lcel_chain
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
import os
import shutil

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_pdf(file: UploadFile):
    os.makedirs("./pdfs", exist_ok=True)
    file_path = f"./pdfs/{file.filename}"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return {"message": f"✅ Uploaded {file.filename}"}

@app.post("/ingest")
async def ingest_endpoint():
    try:
        ingest_pdf()
        return {"message": "✅ PDF ingested and FAISS index saved."}
    except Exception as e:
        return {"error": str(e)}

@app.post("/query")
async def query_endpoint(query: str = Form(...)):
    try:
        # ✅ Only load existing index, never re-ingest
        if not os.path.exists(INDEX_DIR):
            return {"error": "❌ No FAISS index found. Please call /ingest first."}

        chain = build_lcel_chain()
        response = chain.invoke(query)
        return {"response": response}

    except Exception as e:
        return {"error": str(e)}

@app.get("/")
def home():
    return {"message": "Healthcare RAG API is running 🚀"}
