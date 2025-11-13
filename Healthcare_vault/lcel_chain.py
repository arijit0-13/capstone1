from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

INDEX_DIR = "./health_faiss_index"

def build_lcel_chain():
    """Load FAISS and create an LLM-based retrieval chain."""
    embedding = OllamaEmbeddings(model="mistral")

    vectordb = FAISS.load_local(INDEX_DIR, embedding, allow_dangerous_deserialization=True)
    faiss_retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # lightweight BM25 hybrid retriever
    bm25_retriever = BM25Retriever.from_texts(
        [doc.page_content for doc in vectordb.similarity_search("sample", k=10)]
    )

    hybrid_retriever = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[0.7, 0.3]
    )

    llm = OllamaLLM(model="mistral")

    prompt = ChatPromptTemplate.from_template(
        "Use the following context to answer the question accurately.\n\n"
        "Context:\n{context}\n\nQuestion: {input}"
    )

    chain = (
        {"context": hybrid_retriever, "input": lambda x: x}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
