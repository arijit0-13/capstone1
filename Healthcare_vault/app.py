"""
app.py
------
FastAPI backend for Healthcare Regulation Vault.
Endpoints:
 - /ingest : upload new PDFs
 - /query  : ask questions about HIPAA
"""

import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from ingest import ingest_pdf
from lcel_chain import build_lcel_chain

app = FastAPI(title="Healthcare Regulation Vault (Local RAG)")
chain = None  # lazy load

@app.post("/ingest")
async def upload_pdf(file: UploadFile = File(...)):
    os.makedirs("data", exist_ok=True)
    file_path = f"data/{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())
    ingest_pdf(file_path)
    return {"status": "success", "file": file.filename}

@app.post("/query")
async def query_hipaa(question: str = Form(...)):
    global chain
    if chain is None:
        chain = build_lcel_chain()
    try:
        answer = chain.invoke(question)
        return {"query": question, "answer": answer}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
