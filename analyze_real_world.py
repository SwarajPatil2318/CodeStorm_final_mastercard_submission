import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

data_dir = Path("/home/swaraj-patil/MASTER_CARD_HACK/data/generated/real_world")

# Grouped describe output format function
def print_describe(df, name):
    print(f"\n================ {name.upper()} ================")
    if df.empty:
        print("No data.")
        return
    
    fraud_only = df[df["is_fraud"] == True]
    legit_only = df[df["is_fraud"] == False]
    
    print("\n--- AMOUNT DESCRIBE BY IS_FRAUD ---")
    desc = df.groupby("is_fraud")["amount"].describe()
    print(desc)

dfs = []
for modality in ["tabular", "graph"]:
    filename = "dataset.csv" if modality == "tabular" else "transactions.csv"
    file = data_dir / modality / filename
    if file.exists():
        df = pd.read_csv(file)
        df["modality"] = modality
        dfs.append(df)

if dfs:
    df_all = pd.concat(dfs, ignore_index=True)
    
    # Per-modality describe()
    print_describe(df_all[df_all["modality"] == "tabular"], "Tabular Only")
    print_describe(df_all[df_all["modality"] == "graph"], "Graph Only")
    print_describe(df_all, "Combined")
    
    fraud_only = df_all[df_all["is_fraud"] == True]
    legit_only = df_all[df_all["is_fraud"] == False]
    
    # 3. IQR Overlap per vector
    print("\n================ IQR OVERLAP PER VECTOR ================")
    if not legit_only.empty:
        q25 = legit_only["amount"].quantile(0.25)
        q75 = legit_only["amount"].quantile(0.75)
        print(f"Legit IQR: [{q25:.2f}, {q75:.2f}]")
        
        for ftype, group in fraud_only.groupby("fraud_type"):
            in_iqr = group[(group["amount"] >= q25) & (group["amount"] <= q75)]
            pct = (len(in_iqr) / len(group)) * 100
            flag = ""
            if pct < 1.0:
                flag = " [!] WARNING: <1% (Too separable)"
            elif pct > 90.0:
                flag = " [!] WARNING: >90% (Not separable enough)"
            print(f"  {pct:>6.2f}% | {ftype}{flag}")
    
    print("\n================ DUSTING ATTACK VALIDATION ================")
    dusting = df_all[df_all["fraud_type"] == "Dusting Attack for Wallet De-Anonymization"]
    if not dusting.empty:
        print(f"Dusting Attack Mean: {dusting['amount'].mean():.2f}")
        print(f"Dusting Attack Max: {dusting['amount'].max():.2f}")
        
else:
    print("No data found!")
