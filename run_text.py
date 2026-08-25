import pandas as pd
from backend.engines.run_all_generation import load_scenario, filter_vectors
from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality
from backend.engines import text_engine
from backend.engines.scenario_utils import allocate_fraud_budget
from pathlib import Path

def run_text_only():
    scenario = load_scenario("real_world")
    configs = load_vector_configs()
    vecs = [v for v in configs if v.modality == Modality.TEXT]
    
    target_fraud_rate = 1.0 - scenario.get("text_legit_ratio", 0.5)
    total_n = scenario.get("total_n", 50000)
    target_fraud_n = int(total_n * target_fraud_rate)
    target_fraud_n = min(1000, target_fraud_n)
    
    weighting = scenario.get("weighting", "uniform")
    budget = allocate_fraud_budget(vecs, target_fraud_n, weighting)
    
    all_fraud = []
    for v in vecs:
        n_samples = budget[v.vector_id]
        if n_samples == 0: continue
        fraud = text_engine.generate_fraud_text(v, n=n_samples)
        all_fraud.extend(fraud)
        
    fraud_count = len(all_fraud)
    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
    legit_n = max(100, legit_n)
    
    legit = text_engine.generate_legit_corpus(n=legit_n)
    
    df_legit = pd.DataFrame(legit)
    df_fraud = pd.DataFrame(all_fraud)
    df_all = pd.concat([df_legit, df_fraud], ignore_index=True)
    
    out_dir = Path("/home/swaraj-patil/MASTER_CARD_HACK/data/generated/real_world/text")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_dir / "corpus.csv", index=False)
    
    print("Generation complete.")
    print("SAMPLED ROWS:")
    for t in df_all.sample(10)["text"].tolist():
        print(f"- {t!r}")
        
    print("\nLENGTH DESCRIBE:")
    print(df_all["text"].str.len().describe())

if __name__ == '__main__':
    run_text_only()
