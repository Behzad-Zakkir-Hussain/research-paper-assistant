"""
retriever.py
------------
Responsible for ONE job: given a question, find the most relevant
chunks from the FAISS index, and report how confident that match is.
"""

from research_assistant.config import TOP_K


def retrieve_relevant_chunks(question, chunks, index, embed_model, top_k=TOP_K):
    """
    Returns:
        retrieved (list of chunk dicts) - the top matching chunks
        best_distance (float) - lower = more confident match (FAISS L2 distance)
    """
    question_embedding = embed_model.encode([question], convert_to_numpy=True)
    distances, indices = index.search(question_embedding, top_k)

    retrieved = [chunks[i] for i in indices[0]]
    best_distance = distances[0][0]

    return retrieved, best_distance
