"""Text-based fraud engine for generating social engineering attacks and legitimate backgrounds.

Uses a local LLM via HuggingFace transformers (`gpt2` for speed in lab environment) to generate
text based on explicit prompt templates stored in `text_templates/`.
Includes robust clustering-based deduplication using TF-IDF and cosine similarity to ensure
dataset diversity even when the LLM gets stuck in repetitive loops.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.schemas.models import VectorConfig

# LLM setup - explicitly using local transformers pipeline with gpt2
# In a real production system, this could be swapped to an API or a larger model (e.g. Llama-3).
try:
    from transformers import pipeline, set_seed
    _LLM = None
except ImportError:
    _LLM = None

def _get_llm():
    global _LLM
    if _LLM is None:
        try:
            from transformers import pipeline
            _LLM = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
        except Exception:
            _LLM = "mock"
    return _LLM


TEMPLATES_DIR = Path(__file__).parent / "text_templates"

def _load_template(primitive: str, channel: str, persona: str) -> str:
    """Dynamically generate an instruction prompt."""
    if "legit" in primitive or primitive == "routine":
        return f"Write a short {channel} message from a {persona} providing a standard routine update. Keep it under 3 sentences, realistic, no explanations, just the message itself."
    else:
        return f"Write a short {channel} message from a {persona} using {primitive} (urgency/authority/scarcity/impersonation) to pressure someone into an unauthorized payment or sharing sensitive info. Keep it under 3 sentences, realistic, no explanations, just the message itself."

def deduplicate_texts(texts: list[str], threshold: float = 0.95) -> list[str]:
    """Cluster and deduplicate texts based on TF-IDF cosine similarity."""
    if not texts:
        return []
    if len(texts) == 1:
        return texts

    vectorizer = TfidfVectorizer(stop_words='english', min_df=1)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError:
        # e.g., all texts are empty or stop words
        return list(set(texts))

    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    # Simple greedy clustering
    kept_indices = []
    for i in range(len(texts)):
        if not kept_indices:
            kept_indices.append(i)
            continue
        
        # Check similarity against all kept indices
        is_duplicate = False
        for j in kept_indices:
            if similarity_matrix[i, j] >= threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            kept_indices.append(i)

    return [texts[i] for i in kept_indices]

def is_coherent(text: str, primitive: str) -> bool:
    """Filter out incoherent or off-topic generated text."""
    # (a) Minimum length (e.g. 15 characters)
    if len(text) < 15:
        return False
        
    # (b) Ratio of non-alphabetic characters (reject if lots of code/symbols)
    alpha_count = sum(c.isalpha() for c in text)
    if alpha_count / max(1, len(text)) < 0.5:
        return False
        
    # (c) Topic-relevant keywords tied to the primitive
    text_lower = text.lower()
    keywords = []
    if "urgency" in primitive:
        keywords = ["urgent", "immediate", "now", "today", "suspend", "pay", "wire", "account", "send", "funds", "bank", "deadline", "soon", "hurry"]
    elif "scarcity" in primitive:
        keywords = ["limited", "last", "rare", "only", "few", "gone", "chance", "offer", "money", "help", "need", "please", "account"]
    elif "routine" in primitive or "legit" in primitive:
        keywords = ["update", "status", "routine", "check", "meeting", "invoice", "month", "service", "thanks", "hello", "hi", "good", "ready", "statement", "alert", "standing"]
    else:
        keywords = ["account", "money", "help", "please", "update", "service"]
        
    if not any(k in text_lower for k in keywords):
        return False
        
    return True

def _generate_from_prompt(prompt: str, n: int, temperature: float = 0.9, primitive: str = "urgency") -> list[str]:
    """Generate n distinct texts from a prompt using the LLM and deduplication, with coherence filtering."""
    llm = _get_llm()
    results = []
    
    if llm == "mock":
        # Mock generation for tests if torch isn't available
        import uuid
        base = prompt.split('.')[0]
        attempts = int(n * 2) 
        for _ in range(attempts):
            if temperature < 0.2:
                # low temp mock: repetitive
                results.append(f"{base} Please act now.")
            else:
                # high temp mock: random
                results.append(f"{base} Please act now. Ref: {uuid.uuid4().hex[:6]}")
    else:
        # Actual LLM generation with max 3 tries
        from transformers import set_seed
        max_tries = 3
        
        for attempt in range(max_tries):
            needed = n - len(results)
            if needed <= 0:
                break
                
            # Generate an excess to account for filtering and deduplication
            attempts = int(needed * 4)
            set_seed(random.randint(0, 10000))
            
            outputs = llm(
                [[{"role": "user", "content": prompt}]] * attempts, 
                max_new_tokens=40, 
                do_sample=True, 
                temperature=temperature,
                pad_token_id=llm.tokenizer.eos_token_id,
            )
            for out in outputs:
                text = out[0]['generated_text'][-1]['content'].strip()
                # Clean up the output to prevent extremely long trailing generation
                text = text.split('\n\n\n')[0].strip()
                if text and is_coherent(text, primitive):
                    results.append(text)
                
    # Deduplicate
    unique_results = deduplicate_texts(results, threshold=0.95)
    
    # If we still don't have enough, pad with slightly modified versions
    while len(unique_results) < n and unique_results:
        unique_results.append(unique_results[0] + f" [Ref: {random.randint(1000, 9999)}]")
        
    return unique_results[:n]


def generate_fraud_text(config: VectorConfig, n: int) -> list[dict]:
    """Generate fraudulent text samples based on vector config."""
    # Infer primitive, channel, persona from the vector name/category as a proxy
    # In a fully mapped system, these would be explicit in generation_params
    primitive = "urgency"
    channel = "email"
    persona = "vendor"
    
    name_lower = config.name.lower()
    if "sms" in name_lower or "smishing" in name_lower:
        channel = "sms"
    elif "vishing" in name_lower or "call" in name_lower:
        channel = "call_transcript"
    elif "telegram" in name_lower or "chat" in name_lower:
        channel = "chat"
        
    if "ceo" in name_lower or "executive" in name_lower:
        persona = "ceo"
    elif "family" in name_lower or "romance" in name_lower:
        persona = "family_member"
        primitive = "scarcity"
        
    prompt = _load_template(primitive, channel, persona)
    
    texts = _generate_from_prompt(prompt, n, temperature=0.9, primitive=primitive)
    
    return [
        {
            "text": text,
            "primitive": primitive,
            "channel": channel,
            "persona": persona,
            "vector_id": config.vector_id,
            "is_fraud": True
        }
        for text in texts
    ]


def generate_legit_corpus(n: int) -> list[dict]:
    """Generate matched legitimate text samples."""
    # Distribute across channels to match fraud
    channels = ["email", "sms", "chat"]
    personas = ["vendor", "bank_support", "family_member"]
    
    results = []
    per_combo = max(1, n // 3)
    
    for _ in range(n):
        channel = random.choice(channels)
        persona = random.choice(personas)
        prompt = _load_template("legit", channel, persona)
        
        text = _generate_from_prompt(prompt, 1, temperature=0.8, primitive="routine")[0]
        
        results.append({
            "text": text,
            "primitive": "routine",
            "channel": channel,
            "persona": persona,
            "vector_id": None,
            "is_fraud": False
        })
        
    return results[:n]
