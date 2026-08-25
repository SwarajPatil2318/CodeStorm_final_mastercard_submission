#!/usr/bin/env python3
"""Diagnostic analysis of the real_world preset scenario (post-fix).

Runs:
  1. fraud_type value_counts()
  2. amount describe() grouped by is_fraud
  3. Log-scale amount distribution plot (fraud vs legit)
  4. Statistical plausibility checks — flags issues in the engine
"""

from __future__ import annotations

import sys
import os

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
from scipy import stats

# ── Generate the scenario ────────────────────────────────────────
print("=" * 72)
print("  Generating real_world scenario (100k txns, ~2% fraud) …")
print("=" * 72)

from backend.engines.tabular_engine import preset_real_world

np.random.seed(42)
import random; random.seed(42)

df = preset_real_world()
print(f"\nDataFrame shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# ── 1. fraud_type value_counts ───────────────────────────────────
print("=" * 72)
print("  1 · fraud_type  value_counts()")
print("=" * 72)
vc = df["fraud_type"].value_counts(dropna=False)
print(vc.to_string())
print()

# Check: any vector with suspiciously few samples?
fraud_only = df[df["is_fraud"]]
fraud_vc = fraud_only["fraud_type"].value_counts()
min_threshold = 5
low_count = fraud_vc[fraud_vc < min_threshold]
if not low_count.empty:
    print(f"⚠  WARNING: {len(low_count)} fraud type(s) have < {min_threshold} samples:")
    print(low_count.to_string())
    print()

# ── 2. amount describe() grouped by is_fraud ─────────────────────
print("=" * 72)
print("  2 · amount.describe()  grouped by is_fraud")
print("=" * 72)
desc = df.groupby("is_fraud")["amount"].describe()
pd.set_option("display.float_format", "{:,.2f}".format)
print(desc.to_string())
print()

# ── 3. Statistical plausibility tests ────────────────────────────
print("=" * 72)
print("  3 · Statistical Plausibility Checks")
print("=" * 72)

legit_amounts = df.loc[~df["is_fraud"], "amount"].values
fraud_amounts = df.loc[df["is_fraud"], "amount"].values

# 3a. KS test — are fraud and legit amounts drawn from the same distribution?
ks_stat, ks_p = stats.ks_2samp(legit_amounts, fraud_amounts)
print(f"\nKolmogorov-Smirnov test (fraud vs legit amounts):")
print(f"  KS statistic = {ks_stat:.4f}")
print(f"  p-value      = {ks_p:.2e}")
if ks_p > 0.05:
    print("  ⚠  FAIL: Cannot reject H₀ — fraud and legit amounts look the SAME.")
    print("          The engine is not differentiating fraud amounts from legit!")
else:
    print("  ✓  Fraud and legit amount distributions differ significantly.")

# 3b. Per-vector check: does each fraud vector have a distinct amount profile?
print("\nPer-vector fraud amount summary vs overall legit amounts:")
legit_median = np.median(legit_amounts)
legit_mean = np.mean(legit_amounts)
print(f"  Legit baseline: mean={legit_mean:,.2f}  median={legit_median:,.2f}")
print()

issues = []
for ft, grp in fraud_only.groupby("fraud_type"):
    cat_amounts = grp["amount"].values
    n = len(cat_amounts)
    cat_mean = np.mean(cat_amounts)
    cat_median = np.median(cat_amounts)
    
    # KS test per vector
    if n >= 10:
        ks_s, ks_p_cat = stats.ks_2samp(legit_amounts, cat_amounts)
    else:
        ks_s, ks_p_cat = float("nan"), float("nan")
    
    flag = ""
    if n < min_threshold:
        flag = " ⚠ TOO FEW SAMPLES"
        issues.append(f"[{ft}] only {n} fraud txns — vector weight too low")
    elif ks_p_cat > 0.05:
        flag = " ⚠ INDISTINGUISHABLE FROM LEGIT"
        issues.append(f"[{ft}] amounts not distinct from legit (KS p={ks_p_cat:.3f})")
    
    print(f"  {ft:<48s}  n={n:>5d}  mean={cat_mean:>14,.2f}  "
          f"median={cat_median:>14,.2f}  KS_p={ks_p_cat:.2e}{flag}")

# 3c. Per-vector: check YAML amount-range compliance
print()
print("Checking YAML amount-range compliance per vector:")
from backend.config.loader import load_vector_configs
from backend.engines.tabular_engine import _extract_amount_range, _infer_rail, _RAIL_AMOUNT_PARAMS

vecs_with_ranges = []
for vc_cfg in load_vector_configs():
    rng = _extract_amount_range(vc_cfg.generation_params)
    if rng and vc_cfg.modality.value == "tabular":
        vecs_with_ranges.append((vc_cfg, rng))
        # Now fraud_type = config.name
        cat_txns = fraud_only[fraud_only["fraud_type"] == vc_cfg.name]
        if len(cat_txns) == 0:
            continue
        lo, hi = rng
        in_range = ((cat_txns["amount"] >= lo) & (cat_txns["amount"] <= hi)).mean()
        rail = _infer_rail(vc_cfg)
        mu, sigma = _RAIL_AMOUNT_PARAMS[rail]
        print(f"  {vc_cfg.vector_id} ({vc_cfg.name}): range=[{lo:,.0f}, {hi:,.0f}] "
              f"rail={rail.value}  n={len(cat_txns)}  in_range={in_range:.1%}")
        if in_range < 0.95:
            issues.append(f"[{vc_cfg.vector_id}] Only {in_range:.0%} of amounts "
                          f"fall within declared range [{lo}, {hi}]")

# 3d. Check for vectors with no amount params (now using fraud-shifted log-normal)
print()
print("Vectors using fraud-shifted log-normal (no explicit amount range):")
all_tabular = [v for v in load_vector_configs() if v.modality.value == "tabular"]
has_range = 0
no_range = 0
for vc_cfg in all_tabular:
    rng = _extract_amount_range(vc_cfg.generation_params)
    if rng:
        has_range += 1
    else:
        no_range += 1
        rail = _infer_rail(vc_cfg)
        mu, sigma = _RAIL_AMOUNT_PARAMS[rail]
        fraud_mu = mu + 1.5 * sigma
        fraud_sigma = sigma * 1.4
        cat_txns = fraud_only[fraud_only["fraud_type"] == vc_cfg.name]
        n = len(cat_txns)
        
        # Check KS against legit amounts for this rail
        rail_legit = df.loc[(~df["is_fraud"]) & (df["payment_rail"] == rail.value), "amount"].values
        if n >= 10 and len(rail_legit) >= 10:
            ks_s, ks_p_rail = stats.ks_2samp(rail_legit, cat_txns["amount"].values)
        else:
            ks_s, ks_p_rail = float("nan"), float("nan")
        
        status = "✓ DISTINCT" if ks_p_rail < 0.05 else "⚠ STILL INDISTINGUISHABLE"
        print(f"  {vc_cfg.vector_id} ({vc_cfg.name}): "
              f"fraud_lognormal(μ={fraud_mu:.1f}, σ={fraud_sigma:.2f}) vs "
              f"legit {rail.value}(μ={mu}, σ={sigma})  n={n}  "
              f"rail_KS_p={ks_p_rail:.2e}  {status}")
        if ks_p_rail > 0.05:
            issues.append(f"[{vc_cfg.vector_id}] {vc_cfg.name}: STILL indistinguishable "
                          f"from legit on {rail.value}")

print(f"\n  Tabular vectors WITH explicit amount range: {has_range}")
print(f"  Tabular vectors WITH fraud-shifted log-normal: {no_range}")

# ── Summary of issues ────────────────────────────────────────────
print()
print("=" * 72)
print("  ISSUES FOUND")
print("=" * 72)
if issues:
    for i, issue in enumerate(issues, 1):
        print(f"  {i}. {issue}")
else:
    print("  ✓ None — all vectors are statistically plausible.")

# ── 4. Plot ──────────────────────────────────────────────────────
print()
print("=" * 72)
print("  4 · Generating log-scale amount distribution plot …")
print("=" * 72)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: overlaid histograms on log scale
ax = axes[0]
bins = np.logspace(np.log10(max(0.01, legit_amounts.min())),
                   np.log10(legit_amounts.max()), 80)
ax.hist(legit_amounts, bins=bins, alpha=0.6, label=f"Legit (n={len(legit_amounts):,})",
        color="#4CAF50", edgecolor="none")
ax.hist(fraud_amounts, bins=bins, alpha=0.7, label=f"Fraud (n={len(fraud_amounts):,})",
        color="#F44336", edgecolor="none")
ax.set_xscale("log")
ax.set_xlabel("Amount (USD, log scale)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("Amount Distribution: Fraud vs Legit", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Right: KDE on log-amounts
ax2 = axes[1]
log_legit = np.log10(legit_amounts[legit_amounts > 0])
log_fraud = np.log10(fraud_amounts[fraud_amounts > 0])

from scipy.stats import gaussian_kde
kde_legit = gaussian_kde(log_legit, bw_method=0.15)
kde_fraud = gaussian_kde(log_fraud, bw_method=0.15)
xs = np.linspace(min(log_legit.min(), log_fraud.min()) - 0.5,
                 max(log_legit.max(), log_fraud.max()) + 0.5, 500)

ax2.fill_between(xs, kde_legit(xs), alpha=0.4, color="#4CAF50", label="Legit")
ax2.fill_between(xs, kde_fraud(xs), alpha=0.4, color="#F44336", label="Fraud")
ax2.plot(xs, kde_legit(xs), color="#388E3C", linewidth=2)
ax2.plot(xs, kde_fraud(xs), color="#D32F2F", linewidth=2)
ax2.set_xlabel("log₁₀(Amount)", fontsize=12)
ax2.set_ylabel("Density", fontsize=12)
ax2.set_title("KDE of log₁₀(Amount): Fraud vs Legit", fontsize=14, fontweight="bold")
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
out_path = os.path.join(os.path.dirname(__file__), "amount_distribution.png")
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"  Saved → {out_path}")
print("  Done.\n")
