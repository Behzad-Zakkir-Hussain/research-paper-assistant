"""
main.py
-------
Entry point for the Research Paper Assistant.
This file doesn't contain any real logic itself — it just calls
the right function from each module, in the right order. This
makes it easy to see the whole pipeline at a glance.

Run with:
    python main.py
"""

from research_assistant.config import PAPERS_FOLDER
from research_assistant.pdf_loader import extract_text_from_all_pdfs
from research_assistant.chunker import chunk_pages
from research_assistant.embedder import load_embedding_model, build_index
from research_assistant.retriever import retrieve_relevant_chunks
from research_assistant.generator import get_llm_client, generate_answer
from research_assistant.config import RELEVANCE_THRESHOLD


def build_pipeline():
    """Loads PDFs, chunks them, and builds the searchable index. Runs once at startup."""
    print("Loading embedding model...")
    embed_model = load_embedding_model()

    print("Setting up Groq client...")
    client = get_llm_client()

    print(f"Extracting text from all PDFs in '{PAPERS_FOLDER}'...")
    pages = extract_text_from_all_pdfs(PAPERS_FOLDER)
    sources_found = sorted(set(p["source"] for p in pages))
    print(f"Loaded {len(sources_found)} paper(s): {sources_found}")

    print("Chunking text...")
    chunks = chunk_pages(pages)
    print(f"Created {len(chunks)} chunks.")

    print("Building embedding index...")
    index = build_index(chunks, embed_model)
    print("Index ready.\n")

    return embed_model, client, chunks, index


def ask_question_loop(embed_model, client, chunks, index):
    """Runs the interactive question-asking loop."""
    while True:
        question = input("Ask a question about the papers (or 'quit' to exit): ")
        if question.lower() == "quit":
            break

        retrieved, best_distance = retrieve_relevant_chunks(
            question, chunks, index, embed_model
        )

        if best_distance > RELEVANCE_THRESHOLD:
            print("\n--- Note ---")
            print("Low confidence: no strongly matching content was found for "
                  "this question. The answer below may be weak or incomplete.")

        answer = generate_answer(question, retrieved, client)

        print("\n--- Answer ---")
        print(answer)

        print("\n--- Chunks searched (not all may be cited above) ---")
        seen = sorted(set((c["source"], c["page"]) for c in retrieved))
        for source, page in seen:
            print(f"  - {source}, Page {page}")
        print()


def main():
    embed_model, client, chunks, index = build_pipeline()
    ask_question_loop(embed_model, client, chunks, index)


if __name__ == "__main__":
    main()
