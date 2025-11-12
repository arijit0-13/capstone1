# bm25_retriever.py
from rank_bm25 import BM25Okapi
from typing import List
import nltk
nltk.download('punkt')

class BM25Retriever:
    def __init__(self, docs: List[str]):
        tokenized = [nltk.word_tokenize(d.lower()) for d in docs]
        self.bm25 = BM25Okapi(tokenized)
        self.docs = docs
        self.tokenized = tokenized

    def get_relevant(self, query: str, top_k=5):
        qtok = nltk.word_tokenize(query.lower())
        scores = self.bm25.get_scores(qtok)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.docs[i], float(scores[i])) for i in ranked]
