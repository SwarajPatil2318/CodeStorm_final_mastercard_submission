from backend.engines.text_engine import _get_llm, _generate_from_prompt, _load_template

llm = _get_llm()
print("LLM is:", type(llm))
prompt = _load_template("urgency", "email", "vendor")
print("Prompt is:", repr(prompt))

texts = _generate_from_prompt(prompt, 1)
print("Generated texts:", texts)
