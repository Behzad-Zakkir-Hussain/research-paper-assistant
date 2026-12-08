"""
embedder.py
-----------
Responsible for ONE job: turning text chunks into numerical vectors
(embeddings) and building a searchable FAISS index from them.
"""

import faiss
from sentence_transformers import SentenceTransformer
from research_assistant.config import EMBEDDING_MODEL_NAME


def load_embedding_model():
    """Loads the sentence-transformers model used to create embeddings."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_index(chunks, embed_model):
    """
    Takes the list of chunk dicts and the embedding model,
    returns a FAISS index ready for similarity search.
    """
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(texts, convert_to_numpy=True)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index
