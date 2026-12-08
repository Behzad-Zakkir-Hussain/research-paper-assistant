from research_assistant.generator import build_prompt, build_multistep_reasoning_prompt

CHUNKS = [{"text": "AI began in 1956.", "page": 2, "source": "pdf2_AI.pdf"}]


def test_prompts_include_context_and_question():
    for builder in (build_prompt, build_multistep_reasoning_prompt):
        prompt = builder("When did AI begin?", CHUNKS)
        assert "pdf2_AI.pdf" in prompt
        assert "When did AI begin?" in prompt
