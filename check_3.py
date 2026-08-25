import pandas as pd
import yaml
from backend.engines.behavioral_engine import generate_behavioral_scenario
from backend.config.loader import load_vector_configs
from backend.engines.run_all_generation import allocate_fraud_budget

def run_check_3():
    with open('backend/config/scenarios.yaml', 'r') as f:
        scenarios = yaml.safe_load(f)
        
    vecs = load_vector_configs()
    beh_vecs = [v for v in vecs if v.modality.value == 'behavioral']
    
    for name, config in scenarios.items():
        target_fr = config.get('behavioral_fraud_rate', 0.0)
        total_n = config.get('total_n', 50000)
        weighting = config.get('weighting', 'uniform')
        
        target_fraud_n = int(total_n * target_fr)
        target_fraud_n = min(2000, target_fraud_n)
        
        budget = allocate_fraud_budget(beh_vecs, target_fraud_n, weighting)
        
        # In run_all_generation:
        # legit_n = int(target_fraud_n / target_fr) - target_fraud_n
        
        n_accounts = int(total_n / 5) # sessions_per_account = 5
        
        # wait, run_all_generation does:
        # fraud_count = sum(budget.values())
        # legit_n = int(fraud_count / target_fr) - fraud_count
        # df_legit = behavioral_engine.generate_behavioral_scenario(beh_vecs, legit_n//5, 5, is_fraud=False)
        # It's better to just run the actual logic
        print(f"Scenario: {name:<20}")
        dir_path = f"/home/swaraj-patil/MASTER_CARD_HACK/data/generated/{name}/behavioral/sessions.csv"
        try:
            df = pd.read_csv(dir_path)
            actual_fr = df["is_fraud"].sum() / len(df)
            gap = abs(target_fr - actual_fr)
            print(f"Requested: {target_fr:.2%} | Actual: {actual_fr:.2%} | Gap: {gap:.2%}")
            if gap > 0.01:
                print(f"  -> Gap exceeds 1 percentage point! Suspected root cause: The budget allocation clamps target_fraud_n to 2000 max, but then `legit_n` is calculated from the CLAMPED fraud_count using `legit_n = int(fraud_count / target_fr) - fraud_count`. If fraud_count is 2000 and target_fr is 0.1, legit_n is 18000. Total = 20000. 2000/20000 = 10%. Wait, that should be exactly correct. Let's see the actual output.")
        except Exception as e:
            print(f"Error reading {name}: {e}")

if __name__ == '__main__':
    run_check_3()
