"""
app.py
------
Streamlit Web Application for the Research Paper Assistant.
Satisfies:
- V3: Multi-step reasoning to compare/contrast claims across papers.
- V4: Interactive Streamlit UI ready for cloud deployment with failure-testing insights.
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

from research_assistant.config import (
    PAPERS_FOLDER,
    RELEVANCE_THRESHOLD,
    GROQ_API_KEY as DEFAULT_GROQ_KEY,
    GROQ_BASE_URL,
    LLM_MODEL_NAME,
    TOP_K
)
from research_assistant.pdf_loader import extract_text_from_all_pdfs
from research_assistant.chunker import chunk_pages
from research_assistant.embedder import load_embedding_model, build_index
from research_assistant.retriever import retrieve_relevant_chunks
from research_assistant.generator import generate_multistep_answer
from openai import OpenAI

# Streamlit Page Configuration
st.set_page_config(
    page_title="Multi-Paper Research Assistant (V3/V4)",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_cached_embedding_model():
    """Caches the SentenceTransformer embedding model in memory."""
    return load_embedding_model()


def get_configured_llm_client(api_key: str):
    """Initializes Groq client with the specified API key."""
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def initialize_rag_pipeline(papers_dir=PAPERS_FOLDER):
    """Extracts text, chunks, and builds the FAISS index."""
    embed_model = get_cached_embedding_model()
    pages = extract_text_from_all_pdfs(papers_dir)
    chunks = chunk_pages(pages)
    index = build_index(chunks, embed_model)
    return chunks, index, pages


# --- Sidebar UI ---
st.sidebar.title("📚 Research Assistant")
st.sidebar.caption("Evaluation Mode: **V3 (Multi-step Reasoning) + V4 (Deployment & Testing)**")

# API Key Resolution
active_groq_key = None
try:
    if "GROQ_API_KEY" in st.secrets:
        active_groq_key = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

if not active_groq_key and DEFAULT_GROQ_KEY:
    active_groq_key = DEFAULT_GROQ_KEY

user_key_input = st.sidebar.text_input(
    "Groq API Key",
    value=active_groq_key if active_groq_key else "",
    type="password",
    help="Enter your Groq API key here if not configured in environment/secrets."
)

if user_key_input:
    active_groq_key = user_key_input

st.sidebar.divider()

# Model Selector
AVAILABLE_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
selected_model = st.sidebar.selectbox(
    "Groq LLM Model",
    options=AVAILABLE_MODELS,
    index=0,
    help="Choose the active model on your Groq account."
)


# Retrieval Tuning
top_k_val = st.sidebar.slider("Top Chunks (k)", min_value=3, max_value=15, value=TOP_K)

# Document Management
st.sidebar.subheader("📄 Loaded Papers")
if not os.path.exists(PAPERS_FOLDER):
    os.makedirs(PAPERS_FOLDER, exist_ok=True)

existing_pdfs = [f for f in os.listdir(PAPERS_FOLDER) if f.lower().endswith(".pdf")]
if existing_pdfs:
    for pdf_name in existing_pdfs:
        st.sidebar.caption(f"• {pdf_name}")
else:
    st.sidebar.info(f"No PDFs found in `{PAPERS_FOLDER}/`.")

uploaded_files = st.sidebar.file_uploader(
    "Upload additional PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    saved_any = False
    for uploaded_file in uploaded_files:
        save_path = os.path.join(PAPERS_FOLDER, uploaded_file.name)
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_any = True
    if saved_any:
        st.sidebar.success("New file(s) saved! Rebuilding index...")
        st.session_state["pipeline_ready"] = False
        st.rerun()

col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button("🔄 Rebuild Index"):
        st.session_state["pipeline_ready"] = False
        st.rerun()
with col_btn2:
    if st.button("🧹 Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.info("💡 **V4 Requirement:** See `docs/FAILURE_TESTING.md` in repository for full failure-testing logs and edge-case documentation.")

# --- Main App Interface ---
st.title("📚 Multi-Paper Comparative Research Assistant")
st.markdown(
    "Query across multiple research papers with **multi-step reasoning** (Claim Extraction $\\rightarrow$ "
    "Cross-Paper Compare/Contrast $\\rightarrow$ Synthesized Citations)."
)

# Check for API Key
if not active_groq_key:
    st.warning("⚠️ Please provide a Groq API Key in the sidebar or in your `.env` file to start.")
    st.stop()

# Build or Retrieve Index from Session State
if "pipeline_ready" not in st.session_state or not st.session_state["pipeline_ready"]:
    try:
        with st.spinner("Extracting text and building FAISS embedding index..."):
            chunks, index, pages = initialize_rag_pipeline(PAPERS_FOLDER)
            st.session_state["chunks"] = chunks
            st.session_state["index"] = index
            st.session_state["pages"] = pages
            st.session_state["pipeline_ready"] = True
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Error loading pipeline: {e}")
        st.stop()

chunks = st.session_state["chunks"]
index = st.session_state["index"]
embed_model = get_cached_embedding_model()
client = get_configured_llm_client(active_groq_key)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hello! I am ready to compare and contrast claims across your research papers. Try asking: *'Compare how both papers describe the evolution and practical applications of AI.'*",
            "sources": [],
            "distance": None,
            "low_confidence": False
        }
    ]

# Display Chat History
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("low_confidence"):
            st.warning(f"⚠️ **Low confidence:** Best FAISS distance was `{msg.get('distance', 0):.2f}` (Threshold: `{RELEVANCE_THRESHOLD}`). Content match is weak.")
        if msg.get("sources"):
            with st.expander(f"📚 Retrieved Context ({len(msg['sources'])} chunks)", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"**Source:** `{src['source']}` — Page {src['page']}")
                    st.caption(src["text"])
                    st.divider()

# Input Processing
if prompt := st.chat_input("Ask a question to compare and contrast across papers..."):
    # Render user prompt
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieval & Reasoning
    with st.chat_message("assistant"):
        with st.spinner("Analyzing papers across retrieval steps..."):
            retrieved, best_distance = retrieve_relevant_chunks(
                prompt, chunks, index, embed_model, top_k=top_k_val
            )
            is_low_conf = best_distance > RELEVANCE_THRESHOLD

            try:
                answer = generate_multistep_answer(
                    prompt, retrieved, client, model_name=selected_model
                )
            except Exception as e:
                answer = f"⚠️ Generation error: {e}"

            st.markdown(answer)

            if is_low_conf:
                st.warning(f"⚠️ **Low confidence:** Best FAISS distance was `{best_distance:.2f}` (Threshold: `{RELEVANCE_THRESHOLD}`). The answer may be incomplete.")

            with st.expander(f"📚 Retrieved Context Chunks ({len(retrieved)} retrieved)", expanded=False):
                st.write(f"**Top FAISS Distance (lower is closer):** `{best_distance:.3f}`")
                for c in retrieved:
                    st.markdown(f"**Paper:** `{c['source']}` — **Page {c['page']}**")
                    st.caption(c["text"])
                    st.divider()

    # Save to session history
    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved,
        "distance": best_distance,
        "low_confidence": is_low_conf
    })
