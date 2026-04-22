#!/usr/bin/env python3
"""
Generate separability/policy diversity figure for the paper.
Plots policy diversity vs CoGATE zero-shot advantage with correlation.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Policy diversity from separability analysis
diversity = {
    "HalfCheetah": 1.547,
    "Ant": 0.878,
    "Walker2d": 0.827,
    "Hopper": 0.259,
}

# CoGATE vs Concat zero-shot gap (percentage points)
# Multi-seed (n=3) means from Table 4 / tab:zeroshot (Ant is single-seed)
cogate_pct = {"HalfCheetah": 73.2, "Ant": 89.9, "Walker2d": 67.2, "Hopper": 55.8}
concat_pct = {"HalfCheetah": 38.5, "Ant": 67.1, "Walker2d": 77.5, "Hopper": 67.2}
gap = {k: cogate_pct[k] - concat_pct[k] for k in diversity}

envs = list(diversity.keys())
x = np.array([diversity[e] for e in envs])
y = np.array([gap[e] for e in envs])

# Correlation
from scipy import stats
slope, intercept, r_value, p_value, _ = stats.linregress(x, y)
r2 = r_value ** 2

fig, ax = plt.subplots(1, 1, figsize=(5, 3.8))

colors = {'HalfCheetah': '#2196F3', 'Ant': '#4CAF50', 'Hopper': '#FF9800', 'Walker2d': '#F44336'}
for e in envs:
    ax.scatter(diversity[e], gap[e], c=colors[e], s=120, zorder=5, edgecolors='black', linewidth=0.8)
    offset_x = 0.03
    offset_y = 1.0
    if e == "Walker2d":
        offset_y = -2.5
    elif e == "Hopper":
        offset_x = 0.05
    ax.annotate(e, (diversity[e] + offset_x, gap[e] + offset_y), fontsize=10)

# Regression line
x_line = np.linspace(0, 1.8, 100)
y_line = slope * x_line + intercept
ax.plot(x_line, y_line, '--', color='gray', alpha=0.7, linewidth=1.5)

ax.set_xlabel('Policy diversity (avg action L2 distance)', fontsize=11)
ax.set_ylabel('CoGATE zero-shot advantage (pp)', fontsize=11)
ax.set_xlim(0, 1.8)
ax.set_ylim(-20, 45)
ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.3)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('paper/figures/policy_diversity_vs_advantage.pdf', bbox_inches='tight', dpi=150)
plt.savefig('paper/figures/policy_diversity_vs_advantage.png', bbox_inches='tight', dpi=150)
# also write to repo-root figures/ for symmetry (kept in sync to prevent drift)
plt.savefig('figures/policy_diversity_vs_advantage.pdf', bbox_inches='tight', dpi=150)
plt.savefig('figures/policy_diversity_vs_advantage.png', bbox_inches='tight', dpi=150)
print(f"Pearson r = {r_value:.3f}, R² = {r2:.3f}, p = {p_value:.4f}")
print(f"Slope = {slope:.2f}, Intercept = {intercept:.2f}")
print("Saved to figures/policy_diversity_vs_advantage.pdf")
