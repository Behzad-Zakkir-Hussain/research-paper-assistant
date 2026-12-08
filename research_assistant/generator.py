"""
generator.py
------------
Responsible for ONE job: taking the retrieved chunks + the user's
question, and asking the LLM (via Groq) to produce a grounded,
cited answer.
"""

from openai import OpenAI
from research_assistant.config import GROQ_API_KEY, GROQ_BASE_URL, LLM_MODEL_NAME, MAX_TOKENS


def get_llm_client():
    """Creates and returns the Groq client (OpenAI-compatible)."""
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)


def build_prompt(question, retrieved_chunks):
    """Builds the grounded prompt from retrieved chunks + the question."""
    context = "\n\n".join(
        [f"[Source: {c['source']}, Page {c['page']}]: {c['text']}"
         for c in retrieved_chunks]
    )

    prompt = (
        "Answer the question using ONLY the context below, which may come from multiple papers.\n"
        "If different sources agree, say so. If they disagree, clearly explain the disagreement and cite each source separately.\n"
        "If the answer is not contained in the context, say \"The answer isn't found in the provided documents.\"\n"
        "Always cite the specific paper filename and page number(s) that support your answer.\n\n"
        "Formatting rules (important):\n"
        "- Write in plain text only. Do NOT use markdown tables, pipe characters (|), or asterisks for bold/italic.\n"
        "- Use simple paragraphs or a numbered/dashed list if needed.\n"
        "- Keep citations inline like this: (Source: filename.pdf, Page X)\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    return prompt


def clean_markdown(text):
    """Strips common markdown symbols the LLM sometimes adds despite instructions."""
    text = text.replace("**", "")   # bold markers
    text = text.replace("__", "")   # alternate bold/italic markers
    text = text.replace("|", " ")   # table pipe characters
    return text


def generate_answer(question, retrieved_chunks, client):
    """Sends the prompt to the LLM and returns the generated answer text."""
    prompt = build_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
        model=LLM_MODEL_NAME,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        return ("(No answer text returned — the model may have used all its "
                "tokens on internal reasoning. Try increasing MAX_TOKENS in "
                "config.py, or simplify the question.)")

    return clean_markdown(answer)


def build_multistep_reasoning_prompt(question, retrieved_chunks):
    """
    Builds a structured prompt enforcing V3 multi-step reasoning:
    Step 1: Extract specific claims per paper.
    Step 2: Compare & contrast (consensus, divergence, contradictions).
    Step 3: Synthesize final answer with precise citations.
    """
    context = "\n\n".join(
        [f"[Source: {c['source']}, Page {c['page']}]: {c['text']}"
         for c in retrieved_chunks]
    )

    prompt = (
        "You are an expert AI research assistant. Your task is to provide a grounded, "
        "rigorous, and multi-step comparative analysis across the provided research papers.\n\n"
        "Guidelines:\n"
        "1. Answer using ONLY the context provided below.\n"
        "2. If the context does not contain enough information, state clearly: "
        "\"The answer isn't found in the provided documents.\"\n"
        "3. You MUST follow this exact 3-step structured output format:\n\n"
        "### Step 1: Claim Extraction by Document\n"
        "Identify and extract what each individual paper states regarding the question. Group points by document.\n\n"
        "### Step 2: Compare & Contrast Analysis\n"
        "- **Consensus:** Where do the papers agree or reinforce each other?\n"
        "- **Divergence / Differences:** Where do their methodologies, scopes, or conclusions differ?\n"
        "- **Gaps:** Does one paper address something the other omits?\n\n"
        "### Step 3: Synthesized Answer & Citations\n"
        "Provide a direct, cohesive summary answer to the user's question, integrating the findings. "
        "Always cite every fact inline in this format: (Source: filename.pdf, Page X).\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Output:"
    )
    return prompt


def generate_multistep_answer(question, retrieved_chunks, client, model_name=LLM_MODEL_NAME):
    """Sends the multi-step prompt to Groq and returns the response."""
    prompt = build_multistep_reasoning_prompt(question, retrieved_chunks)
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2500
    )
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        return "No answer text returned — the model may need a simplified question or token limit adjustment."
    return answer
