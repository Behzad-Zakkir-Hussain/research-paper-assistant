"""
Central configuration for the Research Paper Assistant.
Change values here instead of digging through other files.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file, if present

# --- Folders ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPERS_FOLDER = str(PROJECT_ROOT / "data" / "papers")

# --- Chunking settings ---
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between consecutive chunks

# --- Embedding model ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Retrieval settings ---
TOP_K = 9                     # how many chunks to retrieve per question
RELEVANCE_THRESHOLD = 1.2     # FAISS L2 distance above this = "low confidence"

# --- LLM settings (Groq) ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL_NAME = "openai/gpt-oss-20b"
MAX_TOKENS = 1500
