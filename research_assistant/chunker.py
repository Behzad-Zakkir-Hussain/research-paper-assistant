"""
chunker.py
----------
Responsible for ONE job: splitting long page text into smaller,
overlapping chunks so they can be embedded and searched effectively.
"""

from research_assistant.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Takes the output of pdf_loader.extract_text_from_all_pdfs()
    and returns a list of dicts: {"text": ..., "page": ..., "source": ...}
    where each entry is a smaller chunk instead of a whole page.
    """
    chunks = []
    for page_info in pages:
        text = page_info["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text_piece = text[start:end]
            chunks.append({
                "text": chunk_text_piece,
                "page": page_info["page"],
                "source": page_info["source"]
            })
            start = end - overlap
    return chunks
