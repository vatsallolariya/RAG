"""
This code creates a FAISS-based vector store that loads PDF documents, generates embeddings using a transformer model, saves them for fast similarity search, and retrieves the most relevant document chunks for a given text query.
"""

import os
import pickle
from typing import Any, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents.base import Document

from src.embedding_pipeline import EmbeddingPipeline


class FaissVectorStore:
    def __init__(
        self,
        presist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.presist_dir = presist_dir
        os.makedirs(self.presist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


    def build_from_documents(self, documents: List[Document]):
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)
        metadatas = [{"text": chunk.page_content} for chunk in chunks]
        self.add_embeddings(np.array(embeddings).astype("float32"), metadatas)
        self.save()

    def add_embeddings(self, embedding: np.ndarray, metadatas: List[Any] = None):
        dim = embedding.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embedding)
        if metadatas:
            self.metadata.extend(metadatas)

    def save(self):
        faiss_path = os.path.join(self.presist_dir, "faiss.index")
        meta_path = os.path.join(self.presist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
            
    def load(self):
        faiss_path = os.path.join(self.presist_dir, "faiss.index")
        meta_path = os.path.join(self.presist_dir, "metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

    def search(self, query_embedding: np.ndarray, top_k: int = 3):
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({"index": idx, "distance": dist, "metadata": meta})
        print(results)
        return results

    def query(self, query_text: str, top_k: int = 3):
        query_emb = self.model.encode([query_text]).astype("float32")
        return self.search(query_emb, top_k=top_k)

