import pandas as pd
from pathlib import Path

def run_check_2():
    for scenario in ['rtp_stress_test', 'genai_emergence']:
        print(f"=== Scenario: {scenario} ===")
        dir_path = Path(f"/home/swaraj-patil/MASTER_CARD_HACK/data/generated/{scenario}/graph")
        if not dir_path.exists():
            print("Path does not exist. Generating...")
            import subprocess
            subprocess.run(['/home/swaraj-patil/MASTER_CARD_HACK/.venv/bin/python', 'backend/engines/run_all_generation.py', '--scenario', scenario])
        
        try:
            txns = pd.read_csv(dir_path / "transactions.csv", low_memory=False)
            nodes = pd.read_csv(dir_path / "nodes.csv", low_memory=False)
            
            sender_accounts = set(txns['sender_id'].dropna())
            receiver_accounts = set(txns['receiver_id'].dropna())
            all_txn_accounts = sender_accounts.union(receiver_accounts)
            
            node_accounts = set(nodes['account_id'].dropna())
            
            unmatched = all_txn_accounts - node_accounts
            print(f"Unmatched accounts: {len(unmatched)}")
            
            # Check NaNs in degree, louvain_community (if present), account_age_days
            cols_to_check = ['degree', 'account_age_days']
            if 'louvain_community' in nodes.columns:
                cols_to_check.append('louvain_community')
            elif 'community_id' in nodes.columns:
                cols_to_check.append('community_id')
                
            for col in cols_to_check:
                nans = nodes[col].isna().sum()
                print(f"NaNs in {col}: {nans}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == '__main__':
    run_check_2()
