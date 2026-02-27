import faiss
import numpy as np
from embeddings import embed
from config import TOP_K

class VectorStore:
    def __init__(self, docs):
        self.docs = docs
        self.embeddings = embed(docs)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(self.embeddings))

    def search(self, query):
        query_embedding = embed(query)
        D, I = self.index.search(np.array(query_embedding), TOP_K)
        score = D[0][0]
        context = self.docs[I[0][0]]
        return score, context