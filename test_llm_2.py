from backend.engines.text_engine import _get_llm, _generate_from_prompt, _load_template

llm = _get_llm()
prompt = _load_template("urgency", "email", "vendor")
print("Prompt is:", repr(prompt))

outputs = llm(
    [prompt], 
    max_new_tokens=40, 
    do_sample=True, 
    temperature=0.9,
    pad_token_id=50256,
    return_full_text=False
)
print("return_full_text=False:", outputs)
