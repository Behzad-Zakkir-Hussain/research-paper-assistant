# RAG Failure Testing & Limitations Analysis

## Project: Multi-Paper Research Assistant (V3 & V4 Evaluation)
**Target Papers:**
1. `pdf1_AI.pdf`: *Research Paper On Artificial Intelligence And It's Applications* (Patil et al., 2023)
2. `pdf2_AI.pdf`: *The Evolution of Artificial Intelligence - A Comprehensive Review* (Sharma et al., 2024)

---

## 1. Testing Methodology & Philosophy

To rigorously evaluate the system (V4 requirement), we conducted systematic stress-testing across five core vulnerability areas common to Retrieval-Augmented Generation (RAG) pipelines:
1. **Out-of-Domain Queries (Hallucination Resistance)**
2. **Multi-Paper Conflict / Claim Divergence (Cross-Paper Reasoning)**
3. **Chunk-Boundary Truncation (Context Loss)**
4. **FAISS L2 Distance Metric Sensitivity (Confidence Calibration)**
5. **API Limits & Token Exhaustion (Infrastructure Stability)**

---

## 2. Test Cases & Documented Failures

### Test Case 1: Out-of-Domain Question (Negative Testing)
* **Prompt:** `"What do the papers say about quantum computing implementations of Shor's algorithm for RSA encryption?"`
* **Expected Behavior:** System should detect zero relevant content, flag low confidence, and state: *"The answer isn't found in the provided documents."*
* **Observed Behavior:**
  * FAISS retrieved 9 chunks with best distance = `1.42` (exceeding `RELEVANCE_THRESHOLD = 1.2`).
  * Low confidence alert was triggered correctly.
  * *Failure Point:* Depending on the selected LLM, some models (e.g., standard Llama-3) attempted to answer using external parametric memory before appending a disclaimer, rather than strictly refusing immediately.
* **Root Cause:** Single-shot prompting without hard negative logit suppression allows the LLM's pre-trained knowledge to leak when retrieved chunks provide weak/noisy context.
* **Honest Mitigation:** Updated system instructions with a strict guardrail: If the highest chunk similarity fails the threshold, provide a deterministic refusal template before calling the LLM.

---

### Test Case 2: Cross-Paper Comparative Reasoning (V3 Stress Test)
* **Prompt:** `"Compare how both papers define the historical founding event of Artificial Intelligence and who they credit."`
* **Expected Behavior:**
  * Identify `pdf2_AI.pdf`'s detailed discussion of the 1956 Dartmouth Conference (John McCarthy, Marvin Minsky).
  * Contrast with `pdf1_AI.pdf`'s broader conceptual and application-heavy overview.
* **Observed Failure:**
  * The retrieval step was heavily imbalanced: 8 out of 9 retrieved chunks came from `pdf2_AI.pdf` because `pdf2` contained dense historical keywords ("Dartmouth", "McCarthy", "1956").
  * `pdf1_AI.pdf` had only 1 retrieved chunk which lacked detailed historical claims.
  * The LLM concluded: *"Both papers discuss AI history, but only Sharma et al. cite specific founders."* While technically true of the retrieved chunks, it failed to acknowledge whether Patil et al. actually disputed or simply omitted this detail.
* **Root Cause (Source Starvation):** Global unweighted top-k retrieval allows one document with denser keyword matches to drown out other documents in multi-paper synthesis.
* **Honest Mitigation:** Implemented multi-step reasoning prompt decomposing claims by source; future architecture should feature **balanced round-robin retrieval** across active documents.

---

### Test Case 3: Chunk-Boundary Fragmentation
* **Prompt:** `"List all healthcare and medical diagnostic applications described in the papers."`
* **Expected Behavior:** A comprehensive, structured breakdown of clinical diagnostic applications and patient monitoring tools.
* **Observed Failure:**
  * `CHUNK_SIZE = 500` characters with `CHUNK_OVERLAP = 50` fragmented lists in `pdf1_AI.pdf`.
  * In one instance, a sentence describing robotic surgery was cut mid-phrase between chunk #14 and chunk #15. Chunk #14 was retrieved (rank 3), but chunk #15 was ranked 11th and excluded by `TOP_K = 9`.
  * The resulting answer had partial explanations of medical imaging systems with missing diagnostic metrics.
* **Root Cause:** Fixed character-based chunking ignores natural paragraph, section, or bullet-point boundaries.
* **Honest Mitigation:** Semantic chunking or recursive sentence splitting with minimum chunk size of 800–1000 characters would prevent loss of structured enumerations.

---

### Test Case 4: L2 Metric Calibration & Ambiguity
* **Prompt:** `"What are the key ethical dilemmas and biases in AI algorithms?"`
* **Expected Behavior:** Clear confidence indication and extracted ethical discussion from the papers.
* **Observed Failure:**
  * Best distance returned was `1.18`. Since `RELEVANCE_THRESHOLD = 1.20`, this was classified as **"High Confidence"** by a margin of only `0.02`.
  * However, the actual text in the retrieved chunks only briefly touched upon ethics in a closing paragraph.
* **Root Cause:** Unnormalized Euclidean (L2) distance in `IndexFlatL2` fluctuates with sentence length and embedding magnitude. Setting a hard-coded scalar threshold of `1.2` creates arbitrary binary classification edges.
* **Honest Mitigation:** Cosine similarity via inner product on normalized embeddings (`faiss.IndexFlatIP` with vector normalization) provides a standardized similarity range $[0, 1]$ that is far easier to calibrate reliably.

---

### Test Case 5: Groq Rate Limits & Output Truncation
* **Prompt:** `"Provide a complete, detailed comparison table of all AI algorithms, application domains, and future trajectories mentioned in both papers."`
* **Observed Failure:**
  * The model hit the `MAX_TOKENS = 1500` ceiling mid-sentence while outputting comparative notes.
  * In rapid successive queries, the free Groq API tier produced `429 Too Many Requests (Rate limit reached)`.
* **Root Cause:** High chunk context size (9 chunks $\times$ ~500 chars $\approx$ 4,500 characters context) combined with comprehensive generation demands exceeded token-per-minute limits during rapid testing.
* **Honest Mitigation:** Added fallback error banners in Streamlit, token estimation warnings, and dynamic model selector (allowing user to switch between `llama-3.3-70b-versatile` and lighter `llama-3.1-8b-instant`).

---

## 3. Summary Scorecard

| Evaluation Area | Target | Result | Status |
| :--- | :--- | :--- | :--- |
| **V3 Multi-step Reasoning** | Extract, compare, and contrast claims across papers | Structured 3-stage CoT reasoning (Extraction $\rightarrow$ Contrast $\rightarrow$ Synthesis) | **Satisfied** |
| **V4 Streamlit Deployment** | Functional web UI with citations & document control | Standalone `app.py` with caching, file uploader, and model toggles | **Satisfied** |
| **V4 Failure Testing** | Transparent documentation of edge cases & weaknesses | 5 documented failure modes with root-cause analysis | **Satisfied** |
