# Multi-Paper Research Assistant (RAG)

An intelligent, multi-paper research assistant powered by **Retrieval-Augmented Generation (RAG)**, dense semantic embeddings, and high-speed LLM reasoning.

This project enables researchers to query multiple academic PDFs simultaneously, automatically extracting claims, performing **multi-step comparative analysis (V3)**, and outputting grounded answers with exact source citations and confidence metrics.

---

## 🌟 Key Features

* **Multi-Document Ingestion:** Automatically reads and parses text from all PDFs in `data/papers/` with precise page and file tracking (`pdfplumber`).
* **Dense Vector Search:** Embeds text chunks with `sentence-transformers/all-MiniLM-L6-v2` and indexes them into high-speed spatial vector storage using **FAISS**.
* **V3 Multi-Step Reasoning Engine:**
  * **Step 1 (Claim Extraction):** Deconstructs individual claims by source document.
  * **Step 2 (Compare & Contrast):** Evaluates consensus, divergences, and informational gaps across papers.
  * **Step 3 (Synthesized Answer):** Formulates a unified conclusion with inline page citations `(Source: filename.pdf, Page X)`.
* **V4 Interactive Streamlit Frontend:**
  * Clean chat interface with conversation history preservation.
  * Dynamic sidebar controls (model selection, $k$-retrieval slider, API key override).
  * On-the-fly PDF uploader with dynamic index re-building.
  * Collapsible evidence drawer displaying exact FAISS $L_2$ distance scores and raw matching text snippets.
* **V4 Honest Failure-Testing:** Rigorously stress-tested across 5 core failure modes documented in [`FAILURE_TESTING.md`](./docs/FAILURE_TESTING.md).

---

## 📂 Repository Structure

```text
.
├── app.py                      # Streamlit web app (entry point)
├── main.py                     # Command-line interface (entry point)
├── research_assistant/         # Core RAG pipeline package
│   ├── __init__.py
│   ├── config.py               # Central settings & model configuration
│   ├── pdf_loader.py           # PDF text extraction with page tracking
│   ├── chunker.py              # Sliding-window text chunking
│   ├── embedder.py             # Embeddings & FAISS index builder
│   ├── retriever.py            # Vector search & distance scoring
│   └── generator.py            # Prompt builders & Groq LLM calls
├── data/
│   └── papers/                 # Source research PDFs
├── docs/
│   └── FAILURE_TESTING.md      # Failure-testing & limitations report
├── tests/                      # pytest unit tests
├── .github/workflows/ci.yml    # GitHub Actions: runs tests on push/PR
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # + test dependencies
├── .env.example                # Template for environment variables
└── .gitignore
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment

Clone this repository and create a virtual or Conda environment:

```bash
# Using Conda
conda create -n research_assistant python=3.10 -y
conda activate research_assistant

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the root directory (based on `.env.example`):

```bash
cp .env.example .env
```

Add your [Groq API Key](https://console.groq.com/keys):

```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

*(Note: In the Streamlit app, users can also input their API key directly in the sidebar).*

---

## 💻 Running the Application

### Option A: Streamlit Web UI (Recommended)

Launch the interactive web application:

```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

### Option B: Command-Line Interface (CLI)

Run the terminal-based Q&A loop:

```bash
python main.py
```

---

## ☁️ Deploying to Streamlit Community Cloud

This repository is pre-configured for 1-click cloud deployment:

1. Push this repository to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click **"New App"** and select:
   * **Repository:** `your-username/your-repo`
   * **Branch:** `main`
   * **Main file path:** `app.py`
4. In **Advanced Settings $\rightarrow$ Secrets**, add your Groq key:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
5. Click **Deploy!**

---

## 🧪 Failure Testing & Transparency

For evaluators and technical auditors: see [`docs/FAILURE_TESTING.md`](./docs/FAILURE_TESTING.md) for detailed analysis of 5 empirical stress tests, including:
* Out-of-Domain Hallucination Resistance
* Multi-Document Source Starvation
* Chunk-Boundary Truncation
* Euclidean Distance Threshold Calibration
* API Rate Limits and Token Boundaries

---

## ✅ Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```
