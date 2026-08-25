import re

with open('analyze_real_world.py', 'r') as f:
    text = f.read()
    
text = text.replace('plt.hist(fraud_only["log_amount"]', 'plt.hist(df_all[df_all["is_fraud"] == True]["log_amount"]')
with open('analyze_real_world.py', 'w') as f:
    f.write(text)
