from research_assistant.chunker import chunk_pages


def test_chunks_keep_source_and_page_metadata():
    pages = [{"text": "a" * 1200, "page": 3, "source": "paper.pdf"}]
    chunks = chunk_pages(pages, chunk_size=500, overlap=50)

    assert len(chunks) > 1
    assert all(c["source"] == "paper.pdf" and c["page"] == 3 for c in chunks)


def test_chunk_size_is_respected():
    pages = [{"text": "x" * 2000, "page": 1, "source": "p.pdf"}]
    chunks = chunk_pages(pages, chunk_size=500, overlap=50)

    assert all(len(c["text"]) <= 500 for c in chunks)


def test_short_page_gives_single_chunk():
    pages = [{"text": "short text", "page": 1, "source": "p.pdf"}]
    assert len(chunk_pages(pages)) == 1
