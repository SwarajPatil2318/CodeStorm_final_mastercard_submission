from transformers import pipeline
import time

t0 = time.time()
try:
    pipe = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
    print(f"Loaded in {time.time()-t0:.1f}s")
    
    messages = [{"role": "user", "content": "Write a short email from a vendor using urgency to pressure someone into an unauthorized payment. Keep it under 3 sentences, realistic, no explanations, just the message itself."}]
    out = pipe(messages, max_new_tokens=50, do_sample=True, temperature=0.7)
    print(out[0]["generated_text"][-1]["content"])
except Exception as e:
    print("Error:", e)
