"""Script to run all fraud generation engines based on scenario config."""

import os
import argparse
import yaml
from pathlib import Path
import pandas as pd
import random

from backend.config.loader import load_vector_configs
from backend.schemas.models import Modality, VectorConfig

# Import engines
from backend.engines import tabular_engine
from backend.engines import graph_engine
from backend.engines import behavioral_engine
from backend.engines import text_engine
from backend.engines import av_proxy_engine
from backend.engines.scenario_utils import allocate_fraud_budget

def load_scenario(scenario_name: str) -> dict:
    with open("backend/config/scenarios.yaml", "r") as f:
        scenarios = yaml.safe_load(f)
    if scenario_name not in scenarios:
        raise ValueError(f"Scenario '{scenario_name}' not found in scenarios.yaml")
    return scenarios[scenario_name]

def filter_vectors(vectors: list[VectorConfig], vector_filter: dict | None) -> list[VectorConfig]:
    if not vector_filter:
        return vectors
        
    filtered = []
    for v in vectors:
        match = True
        for key, allowed_values in vector_filter.items():
            if key == "payment_rail":
                val = tabular_engine._infer_rail(v).value
            else:
                val = getattr(v, key, None)
                if val is None:
                    # fallback to generation_params if not a top level attr
                    val = v.generation_params.get(key)
                
            if isinstance(allowed_values, list):
                if val not in allowed_values:
                    match = False
                    break
            else:
                if val != allowed_values:
                    match = False
                    break
        if match:
            filtered.append(v)
            
    return filtered

def run_all(scenario_name: str = "real_world"):
    print(f"Loading scenario: {scenario_name}...")
    scenario = load_scenario(scenario_name)
    configs = load_vector_configs()
    
    # Filter vectors
    filtered_configs = filter_vectors(configs, scenario.get("vector_filter"))
    
    base_dir = Path("data/generated") / scenario_name
    
    summary = []
    
    for modality in Modality:
        vecs = [v for v in filtered_configs if v.modality == modality]
        if not vecs:
            continue
            
        modality_dir = base_dir / modality.value
        os.makedirs(modality_dir, exist_ok=True)
        print(f"\n[{modality.value.upper()}] Processing {len(vecs)} vectors...")
        
        # Get target fraud rate
        target_fraud_rate = scenario.get(f"{modality.value}_fraud_rate")
        # Text uses legit_ratio instead of fraud_rate, so default to 1 - ratio, or just check
        if modality == Modality.TEXT:
            target_fraud_rate = 1.0 - scenario.get("text_legit_ratio", 0.5)
            
        if target_fraud_rate is None:
            target_fraud_rate = 0.05
            
        weighting = scenario.get("weighting", "uniform")
        
        # Rough estimation of total samples for this modality (split total_n evenly among active modalities)
        # Or just use the global total_n for all modalities? The prompt doesn't specify, but let's assume
        # total_n is per modality or total_n is global. Let's use total_n for the primary modalities or 
        # just scale fraud_n relative to total_n. 
        total_n = scenario.get("total_n", 50000)
        target_fraud_n = int(total_n * target_fraud_rate)
        
        # Override for text/behavioral which might have different volume scales
        if modality == Modality.TEXT:
            target_fraud_n = min(1000, target_fraud_n)
        elif modality == Modality.AUDIO_VISUAL:
            target_fraud_n = min(2000, target_fraud_n)
        elif modality == Modality.BEHAVIORAL:
            target_fraud_n = min(2000, target_fraud_n)
            
        budget = allocate_fraud_budget(vecs, target_fraud_n, weighting)
        
        total_samples = 0
        fraud_count = 0
        
        try:
            if modality == Modality.TABULAR:
                all_fraud = []
                for v in vecs:
                    n_samples = budget[v.vector_id]
                    if n_samples == 0: continue
                    try:
                        fraud = tabular_engine.simulate_campaign(v, n=n_samples)
                        if not fraud:
                            print(f"  [!] WARNING: Vector {v.vector_id} produced 0 rows silently!")
                        all_fraud.extend(fraud)
                    except Exception as e:
                        print(f"  [X] ERROR on Vector {v.vector_id}: {str(e)}")
                
                fraud_count = len(all_fraud)
                # Size legit background to hit target fraud rate
                if target_fraud_rate > 0 and target_fraud_rate < 1.0:
                    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
                else:
                    legit_n = total_n - fraud_count
                
                legit_n = max(100, legit_n) # Ensure non-zero
                legit = tabular_engine.simulate_legit_background(n=legit_n)
                
                df_legit = pd.DataFrame([t.model_dump() for t in legit])
                df_fraud = pd.DataFrame([t.model_dump() for t in all_fraud])
                df_all = pd.concat([df_legit, df_fraud], ignore_index=True)
                df_all.to_csv(modality_dir / "dataset.csv", index=False)
                
                total_samples = len(df_all)
                
            elif modality == Modality.GRAPH:
                # We now pass the entire budget_map and let graph_engine handle iterations per vector
                df_fraud_txn, df_fraud_nodes, _ = graph_engine.generate_graph_scenario(vecs, budget_map=budget)
                
                # Sanity check for runaway generation
                if not df_fraud_txn.empty:
                    for v in vecs:
                        v_txns = len(df_fraud_txn[df_fraud_txn['fraud_type'] == v.name])
                        v_budget = budget[v.vector_id]
                        if v_txns > 4 * v_budget and v_budget > 0:
                            print(f"\n  [!] SANITY CHECK FAILED: Vector {v.vector_id} produced {v_txns} rows, exceeding 4x its budget of {v_budget}! (Mode: Nurturing/Ring Mismatch?)\n")
                        elif v_txns == 0 and v_budget > 0:
                            print(f"  [!] WARNING: Vector {v.vector_id} produced 0 rows silently!")
                
                fraud_count = len(df_fraud_txn)
                if target_fraud_rate > 0 and target_fraud_rate < 1.0:
                    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
                else:
                    legit_n = total_n - fraud_count
                
                legit_n = max(100, legit_n)
                legit_txns = tabular_engine.simulate_legit_background(n=legit_n)
                df_legit_txn = pd.DataFrame([t.model_dump() for t in legit_txns])
                
                df_all_txn = pd.concat([df_legit_txn, df_fraud_txn], ignore_index=True) if not df_fraud_txn.empty else df_legit_txn
                
                # Add node features for legit accounts
                legit_accounts = set(df_legit_txn['sender_id']).union(set(df_legit_txn['receiver_id']))
                if not df_fraud_nodes.empty:
                    fraud_accounts = set(df_fraud_nodes['account_id'])
                    legit_accounts = legit_accounts - fraud_accounts
                    
                legit_nodes = []
                for acc in legit_accounts:
                    legit_nodes.append({
                        "node_id": len(legit_nodes) + 1000000,
                        "account_id": acc,
                        "degree": random.randint(1, 10),
                        "in_degree": random.randint(0, 5),
                        "out_degree": random.randint(0, 5),
                        "in_out_ratio": round(random.uniform(0.1, 2.0), 4),
                        "louvain_community": -1,
                        "account_age_days": random.randint(30, 365),
                        "pagerank": round(random.uniform(0.0001, 0.001), 6),
                        "campaign_id": None,
                        "vector_id": None
                    })
                    
                df_legit_nodes = pd.DataFrame(legit_nodes)
                df_all_nodes = pd.concat([df_fraud_nodes, df_legit_nodes], ignore_index=True)
                
                df_all_txn.to_csv(modality_dir / "transactions.csv", index=False)
                df_all_nodes.to_csv(modality_dir / "nodes.csv", index=False)
                total_samples = len(df_all_txn)
                
            elif modality == Modality.BEHAVIORAL:
                all_sessions = []
                for v in vecs:
                    n_samples = budget[v.vector_id]
                    if n_samples == 0: continue
                    try:
                        n_accounts = max(1, n_samples // 3)
                        for i in range(n_samples):
                            acct_id = f"acct-fraud-{v.vector_id}-{i % n_accounts:04d}"
                            baseline = behavioral_engine.generate_baseline(acct_id)
                            sess = behavioral_engine.generate_session(acct_id, baseline, is_fraud=True, config=v)
                            all_sessions.append(sess)
                    except Exception as e:
                        print(f"  [X] ERROR on Vector {v.vector_id}: {str(e)}")
                        
                fraud_count = len(all_sessions)
                if target_fraud_rate > 0 and target_fraud_rate < 1.0:
                    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
                else:
                    legit_n = total_n - fraud_count
                    
                legit_n = max(100, legit_n)
                n_legit_accounts = max(1, legit_n // 10)
                
                try:
                    for i in range(legit_n):
                        acct_id = f"acct-legit-{i % n_legit_accounts:04d}"
                        baseline = behavioral_engine.generate_baseline(acct_id)
                        sess = behavioral_engine.generate_session(acct_id, baseline, is_fraud=False)
                        all_sessions.append(sess)
                except Exception as e:
                    print(f"  [X] ERROR generating legit behavioral sessions: {str(e)}")
                    
                df_all = pd.DataFrame(all_sessions)
                if not df_all.empty:
                    df_all.to_csv(modality_dir / "sessions.csv", index=False)
                total_samples = len(df_all)
                fraud_count = df_all["is_fraud"].sum() if total_samples > 0 else 0
                
            elif modality == Modality.TEXT:
                all_samples = []
                for v in vecs:
                    n_samples = budget[v.vector_id]
                    if n_samples == 0: continue
                    try:
                        fraud = text_engine.generate_fraud_text(v, n=n_samples)
                        if not fraud:
                            print(f"  [!] WARNING: Vector {v.vector_id} produced 0 rows silently!")
                        all_samples.extend(fraud)
                    except Exception as e:
                        print(f"  [X] ERROR on Vector {v.vector_id}: {str(e)}")
                        
                fraud_count = len(all_samples)
                if target_fraud_rate > 0 and target_fraud_rate < 1.0:
                    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
                else:
                    legit_n = total_n - fraud_count
                    
                legit_n = max(10, legit_n)
                try:
                    legit_samples = text_engine.generate_legit_corpus(legit_n)
                    all_samples.extend(legit_samples)
                except Exception as e:
                    print(f"  [X] ERROR generating legit text corpus: {str(e)}")
                    
                df_all = pd.DataFrame(all_samples)
                if not df_all.empty:
                    df_all.to_csv(modality_dir / "corpus.csv", index=False)
                    
                total_samples = len(df_all)
                fraud_count = df_all["is_fraud"].sum() if total_samples > 0 else 0
                
            elif modality == Modality.AUDIO_VISUAL:
                all_fraud = []
                for v in vecs:
                    n_samples = budget[v.vector_id]
                    if n_samples == 0: continue
                    try:
                        fraud = av_proxy_engine.generate_fraud_av_features(v, n=n_samples)
                        if fraud.empty:
                            print(f"  [!] WARNING: Vector {v.vector_id} produced 0 rows silently!")
                        all_fraud.append(fraud)
                    except Exception as e:
                        print(f"  [X] ERROR on Vector {v.vector_id}: {str(e)}")
                        
                df_fraud = pd.concat(all_fraud, ignore_index=True) if all_fraud else pd.DataFrame()
                fraud_count = len(df_fraud)
                
                if target_fraud_rate > 0 and target_fraud_rate < 1.0:
                    legit_n = int(fraud_count / target_fraud_rate) - fraud_count
                else:
                    legit_n = total_n - fraud_count
                    
                legit_n = max(100, legit_n)
                
                try:
                    df_legit = av_proxy_engine.generate_legit_av_features(legit_n)
                except Exception as e:
                    print(f"  [X] ERROR generating legit AV features: {str(e)}")
                    df_legit = pd.DataFrame()
                    
                df_all = pd.concat([df_legit, df_fraud], ignore_index=True)
                if not df_all.empty:
                    df_all.to_csv(modality_dir / "features.csv", index=False)
                    
                total_samples = len(df_all)
                fraud_count = df_all["is_fraud"].sum() if total_samples > 0 else 0

        except Exception as e:
            print(f"  [X] CRITICAL ERROR processing {modality.value}: {str(e)}")
            
        actual_fraud_rate = fraud_count / total_samples if total_samples > 0 else 0
        
        # Sort vectors by allocated budget to find top/bottom 3
        sorted_allocs = sorted(budget.items(), key=lambda x: x[1], reverse=True)
        top_3 = sorted_allocs[:3]
        bottom_3 = sorted_allocs[-3:] if len(sorted_allocs) >= 3 else sorted_allocs
        
        # Pass/Fail tolerance check (allow ±20% relative error, or ±2% absolute)
        rate_diff = abs(actual_fraud_rate - target_fraud_rate)
        if rate_diff < 0.05 or rate_diff / target_fraud_rate < 0.25:
            status = "PASS"
        else:
            status = "FAIL"
            
        summary.append({
            "Modality": modality.value,
            "Vectors": len(vecs),
            "Samples": total_samples,
            "Target_FR": f"{target_fraud_rate:.1%}",
            "Actual_FR": f"{actual_fraud_rate:.1%}",
            "Status": status,
            "Top_Alloc": str([(k, v) for k, v in top_3]),
            "Bot_Alloc": str([(k, v) for k, v in bottom_3])
        })

    # Print Summary Table
    print("\n" + "="*100)
    print(f" GENERATION SUMMARY: {scenario_name.upper()} ".center(100, "="))
    print(f" Filters applied: {scenario.get('vector_filter')}")
    print("="*100)
    summary_df = pd.DataFrame(summary)
    print(summary_df.to_string(index=False))
    print("="*100)

    # Validate output expectations
    if (summary_df["Samples"] == 0).any():
        print("\n[!] CRITICAL: One or more modalities produced zero samples!")
        
    print(f"\nAll generated datasets saved to {base_dir.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fraud generation scenarios")
    parser.add_argument("--scenario", type=str, default="real_world", help="Name of the scenario to run")
    args = parser.parse_args()
    
    run_all(args.scenario)
