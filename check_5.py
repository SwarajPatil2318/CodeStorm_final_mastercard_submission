import pandas as pd
from pathlib import Path

def run_check_5():
    for scenario in ['real_world', 'rtp_stress_test', 'genai_emergence']:
        print(f"=== Scenario: {scenario} ===")
        dir_path = Path(f"/home/swaraj-patil/MASTER_CARD_HACK/data/generated/{scenario}/text/corpus.csv")
        if not dir_path.exists():
            print("Path does not exist. Generating...")
            import subprocess
            subprocess.run(['/home/swaraj-patil/MASTER_CARD_HACK/.venv/bin/python', 'backend/engines/run_all_generation.py', '--scenario', scenario])
        
        try:
            df = pd.read_csv(dir_path)
            fraud_only = df[df['is_fraud'] == True]
            counts = fraud_only.groupby('vector_id').size()
            
            for vector_id, count in counts.items():
                flag = " [!] WARNING: < 150 samples" if count < 150 else ""
                print(f"{vector_id}: {count}{flag}")
        except Exception as e:
            print(f"Error reading {scenario}: {e}")

if __name__ == '__main__':
    run_check_5()
