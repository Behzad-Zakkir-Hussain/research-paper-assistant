"""
pdf_loader.py
-------------
Responsible for ONE job: reading PDFs and extracting their text,
while keeping track of which page and which file each piece of
text came from.
"""

import os
import glob
import pdfplumber


def extract_text_from_all_pdfs(folder_path):
    """
    Reads every PDF in `folder_path` and returns a list of dicts:
        {"text": ..., "page": ..., "source": ...}
    One entry per page, per PDF.
    """
    all_pages = []
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in '{folder_path}'. Add some PDF files there first."
        )

    for pdf_path in pdf_files:
        source_name = os.path.basename(pdf_path)
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    all_pages.append({
                        "text": text,
                        "page": i + 1,
                        "source": source_name
                    })
    return all_pages
