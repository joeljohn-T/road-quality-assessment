"""
script5A_ahp.py
Tier 3 — Phase 5 Task 2
Purpose: AHP priority scoring for all 172 Road Decay Zones.
         Computes and validates CR < 0.10.
         Runs sensitivity analysis (±10%, ±20% weight variation).
         Outputs Table 5 (Spearman ρ values).

Method:  Classic (crisp) Saaty AHP on a 3x3 pairwise comparison matrix.
         No fuzzy numbers are used.

Architecture constants (DO NOT CHANGE, defined in common.py):
    w1 = 0.571 (Severity)
    w2 = 0.286 (Traffic Density)
    w3 = 0.143 (Sensor Confidence)
    CR requirement: < 0.10
    Sensitivity acceptance: Spearman ρ > 0.90

Inputs:  phase5B_zones_with_traffic.csv
Outputs: phase5A_zones_scored.csv
         table5_sensitivity_analysis.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (W1, W2, W3, PAIRWISE, SAATY_RI_N3, SEVERITY_MAP, compute_ahp_cr,
                    assign_label, ZONES_TRAFFIC_CSV, ZONES_SCORED_CSV, TABLE5_CSV)

# ── Step 1: AHP Consistency Ratio ─────────────────────────────────────────────
weights_computed, lambda_max, CI, CR = compute_ahp_cr(PAIRWISE)

print("=" * 60)
print("AHP — CONSISTENCY VALIDATION")
print("=" * 60)
print(f"λ_max  = {lambda_max:.6f}")
print(f"CI     = {CI:.6f}")
print(f"RI     = {SAATY_RI_N3}  (Saaty n=3)")
print(f"CR     = {CR:.6f}")
if CR < 0.10:
    print(f"\n✅ CR = {CR:.4f} < 0.10 — CONSISTENT")
else:
    print(f"\n❌ CR = {CR:.4f} ≥ 0.10 — INCONSISTENT")

print(f"\nComputed weights:      {weights_computed.round(4)}")
print(f"Architecture weights:  [{W1}, {W2}, {W3}]")

# ── Step 2: Load zones and score ──────────────────────────────────────────────
df = pd.read_csv(ZONES_TRAFFIC_CSV)
print(f"\nLoaded {len(df)} zones")

df["C1_severity"]   = df["avg_severity"].map(SEVERITY_MAP).fillna(0.33)
df["C2_traffic"]    = df["traffic_density"]
df["C3_confidence"] = df["zone_confidence"].clip(0.0, 1.0)

df["priority_score"] = (
    df["C1_severity"]   * W1 +
    df["C2_traffic"]    * W2 +
    df["C3_confidence"] * W3
)

df["priority_label"] = df["priority_score"].apply(assign_label)

print(f"\nPriority score stats:")
print(f"  Mean: {df['priority_score'].mean():.4f}")
print(f"  Min:  {df['priority_score'].min():.4f}")
print(f"  Max:  {df['priority_score'].max():.4f}")
print(f"\nPriority label distribution:")
print(df["priority_label"].value_counts())

# ── Step 3: Sensitivity Analysis ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("SENSITIVITY ANALYSIS — SPEARMAN RANK CORRELATION")
print("=" * 60)

base    = np.array([W1, W2, W3])
baseline_scores = df["priority_score"].values

rows = []
# Baseline first
rows.append({"Variation": "Baseline", "w1": W1, "w2": W2, "w3": W3,
             "Spearman_rho": 1.0000, "Accepted": "✅"})

for i, cname in enumerate(["w1_Severity", "w2_Traffic", "w3_Confidence"]):
    for delta, tag in [(-20, "-20%"), (-10, "-10%"), (+10, "+10%"), (+20, "+20%")]:
        perturbed = base.copy()
        perturbed[i] = base[i] * (1 + delta / 100)
        perturbed = np.clip(perturbed, 0.001, None)
        perturbed = perturbed / perturbed.sum()

        variant_scores = (
            df["C1_severity"]   * perturbed[0] +
            df["C2_traffic"]    * perturbed[1] +
            df["C3_confidence"] * perturbed[2]
        )
        rho, _ = spearmanr(baseline_scores, variant_scores)
        rows.append({
            "Variation":    f"{cname}_{tag}",
            "w1":           round(perturbed[0], 4),
            "w2":           round(perturbed[1], 4),
            "w3":           round(perturbed[2], 4),
            "Spearman_rho": round(rho, 4),
            "Accepted":     "✅" if rho >= 0.90 else "❌"
        })

table5 = pd.DataFrame(rows)
print(table5[["Variation", "w1", "w2", "w3", "Spearman_rho", "Accepted"]].to_string(index=False))

non_base = table5[table5["Variation"] != "Baseline"]
min_rho  = non_base["Spearman_rho"].min()
mean_rho = non_base["Spearman_rho"].mean()
all_pass = (non_base["Spearman_rho"] >= 0.90).all()

print(f"\nMin  Spearman ρ: {min_rho:.4f}")
print(f"Mean Spearman ρ: {mean_rho:.4f}")
if all_pass:
    print("✅ All variations ρ ≥ 0.90 — SENSITIVITY CRITERION MET")
else:
    failed = non_base[non_base["Spearman_rho"] < 0.90]["Variation"].tolist()
    print(f"❌ Failed: {failed}")

# ── Save ──────────────────────────────────────────────────────────────────────
df.to_csv(ZONES_SCORED_CSV, index=False)
table5.to_csv(TABLE5_CSV, index=False)

print(f"\n✅ Saved: {ZONES_SCORED_CSV.name}")
print(f"✅ Saved: {TABLE5_CSV.name}")
print(f"\n── RECORD THESE IN currenttask.md ──")
print(f"CR = {CR:.4f}")
print(f"Min Spearman ρ = {min_rho:.4f}")
print(f"Mean Spearman ρ = {mean_rho:.4f}")
print(f"All pass: {all_pass}")