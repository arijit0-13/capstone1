# ensemble_retriever.py
from langchain_community.vectorstores import FAISS
from typing import List, Tuple
import json
from bm25_retriever import BM25Retriever

class EnsembleRetriever:
    def __init__(self, faiss_index: FAISS, bm25_retriever:'BM25Retriever', w_faiss=0.7, w_bm25=0.3):
        self.faiss = faiss_index
        self.bm25 = bm25_retriever
        self.w_f = w_faiss
        self.w_b = w_bm25

    def retrieve(self, query: str, k=5):
        faiss_docs = self.faiss.similarity_search_with_score(query, k=k)
        # faiss_docs: list of (Document, score)
        bm25_docs = self.bm25.get_relevant(query, top_k=k)  # (text, score)
        # normalize scores then ensemble
        faiss_scores = [s for (_, s) in faiss_docs]
        bm25_scores = [s for (_, s) in bm25_docs]

        # simple normalization
        def normalize(arr):
            if not arr:
                return []
            minv, maxv = min(arr), max(arr)
            if maxv - minv < 1e-9:
                return [1.0 for _ in arr]
            return [(x - minv) / (maxv - minv) for x in arr]

        nf = normalize(faiss_scores)
        nb = normalize(bm25_scores)

        # map docs to combined score
        combined = {}
        for i, (doc, s) in enumerate(faiss_docs):
            text = getattr(doc, "page_content", str(doc))
            combined[text] = combined.get(text, 0) + self.w_f * nf[i]
        for i, (text, s) in enumerate(bm25_docs):
            combined[text] = combined.get(text, 0) + self.w_b * nb[i]

        # sort and return top-k texts (and a simple score)
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
        return [{"content": t, "score": float(s)} for t, s in ranked]
