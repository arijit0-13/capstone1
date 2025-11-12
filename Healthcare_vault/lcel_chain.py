"""
hybrid_lcel_chain.py
--------------------
Hybrid RAG LCEL chain (FAISS + BM25) using Ollama LLM + embeddings.
"""

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableMap, RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
import os

INDEX_DIR = "health_index"

# Choose your local Ollama LLM model
LLM_MODEL = "mistral"      # or "gpt-4-oss", "llama3.2", etc.
EMBED_MODEL = "nomic-embed-text"

def load_hybrid_retriever():
    """Load FAISS + BM25 retrievers."""
    embedding = OllamaEmbeddings(model=EMBED_MODEL)
    faiss_store = FAISS.load_local(INDEX_DIR, embedding, allow_dangerous_deserialization=True)
    faiss_retriever = faiss_store.as_retriever(search_kwargs={"k": 3})

    # Basic BM25 retriever from FAISS results
    bm25_retriever = BM25Retriever.from_documents(faiss_store.similarity_search("HIPAA"))
    hybrid = EnsembleRetriever(retrievers=[faiss_retriever, bm25_retriever], weights=[0.7, 0.3])
    return hybrid

def build_lcel_chain():
    retriever = load_hybrid_retriever()
    llm = Ollama(model=LLM_MODEL)

    prompt = ChatPromptTemplate.from_template("""
You are a healthcare compliance expert specialized in HIPAA.
Use the context below to answer the query accurately and clearly.

Context:
{context}

Query:
{question}
""")

    chain = (
        RunnableMap({
            "context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])),
            "question": RunnablePassthrough(),
        })
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

if __name__ == "__main__":
    chain = build_lcel_chain()
    question = "What does HIPAA say about patient consent and data sharing?"
    print("💬", chain.invoke(question))
