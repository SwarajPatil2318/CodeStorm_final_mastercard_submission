import os
import pandas as pd
from pathlib import Path
from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality
from backend.engines import text_engine
from backend.engines.scenario_utils import allocate_fraud_budget

def run_fast():
    configs = load_vector_configs()
    vecs = [v for v in configs if v.modality == Modality.TEXT]
    
    # We want just a tiny sample
    target_fraud_n = 50
    budget = allocate_fraud_budget(vecs, target_fraud_n, "uniform")
    
    all_samples = []
    for v in vecs:
        n_samples = budget[v.vector_id]
        if n_samples == 0: continue
        print(f"Generating {n_samples} for {v.vector_id}")
        fraud = text_engine.generate_fraud_text(v, n=n_samples)
        all_samples.extend(fraud)
        
    legit_samples = text_engine.generate_legit_corpus(50)
    all_samples.extend(legit_samples)
    
    df_all = pd.DataFrame(all_samples)
    modality_dir = Path("data/generated/real_world/text")
    os.makedirs(modality_dir, exist_ok=True)
    df_all.to_csv(modality_dir / "corpus.csv", index=False)
    print("Done")

if __name__ == "__main__":
    run_fast()
