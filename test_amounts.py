import pandas as pd
import numpy as np

data_dir = pd.read_csv("/home/swaraj-patil/MASTER_CARD_HACK/data/generated/real_world/tabular/dataset.csv")
data_graph = pd.read_csv("/home/swaraj-patil/MASTER_CARD_HACK/data/generated/real_world/graph/transactions.csv")
df_all = pd.concat([data_dir, data_graph], ignore_index=True)

for fraud_val in [False, True]:
    print(f"\nis_fraud: {fraud_val}")
    print(df_all[df_all.is_fraud == fraud_val]["amount"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]))
