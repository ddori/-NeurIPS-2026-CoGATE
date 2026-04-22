"""Generate CoGATE overview/concept figure for the paper.

Two-panel concept figure, MAML-style: minimal numbers, minimal equations.
  (A) Problem setup: axis-aligned training -> multi-axis zero-shot test
  (B) Architecture: factored multiplicative gates + LoRA on frozen base policy
Numeric values and full equations live in the main text, not here.
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
})

OUTDIR_PAPER = "paper/figures"
OUTDIR_ROOT  = "figures"

C_FROZEN = '#B8CDE8'
C_LORA   = '#F5B8B8'
C_GATE   = '#FFD48A'
C_INPUT  = '#CFE8CF'
C_OUT    = '#D8C7E8'
C_DARK   = '#2B2B2B'
C_MUTED  = '#777'


def rbox(ax, x, y, w, h, color, label, fontsize=10, fontweight='normal', edge=C_DARK, lw=1.2):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=lw, edgecolor=edge, facecolor=color)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight)
    return (x + w / 2, y + h / 2)


def arrow(ax, xy_from, xy_to, color=C_DARK, lw=1.3, style='->', rad=0):
    cs = f"arc3,rad={rad}" if rad else "arc3"
    ax.annotate('', xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle=style, lw=lw, color=color,
                                connectionstyle=cs))


fig = plt.figure(figsize=(12.5, 6.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.8], hspace=0.22)

# Panel A: problem setup
axA = fig.add_subplot(gs[0])
axA.set_xlim(0, 14)
axA.set_ylim(0, 3.2)
axA.axis('off')

axA.text(0.05, 3.0, '(A)  Axis-aligned training, multi-axis test',
         fontsize=12, fontweight='bold')

# Training cross
cx, cy = 2.7, 1.3
axA.annotate('', xy=(cx + 1.3, cy), xytext=(cx - 1.3, cy),
             arrowprops=dict(arrowstyle='->', lw=1.1, color=C_MUTED))
axA.annotate('', xy=(cx, cy + 1.0), xytext=(cx, cy - 1.0),
             arrowprops=dict(arrowstyle='->', lw=1.1, color=C_MUTED))
axA.text(cx + 1.35, cy - 0.12, r'$\theta_i$', fontsize=10)
axA.text(cx + 0.05, cy + 1.05, r'$\theta_j$', fontsize=10)
for t in [-1.0, -0.5, 0.5, 1.0]:
    axA.plot(cx + t, cy, 'o', color='#2a5ea0', markersize=7, zorder=4)
for t in [-0.8, -0.4, 0.4, 0.8]:
    axA.plot(cx, cy + t, 'o', color='#2a5ea0', markersize=7, zorder=4)
axA.plot(cx, cy, 'o', color='#111', markersize=7, zorder=5)
axA.text(cx, 2.65, 'Training', fontsize=10.5, ha='center', fontweight='bold')

# Arrow
arrow(axA, (5.2, 1.4), (7.8, 1.4), lw=2.0)
axA.text(6.5, 1.7, 'zero-shot', fontsize=10.5, ha='center', fontweight='bold')

# Test grid
gx, gy = 9.4, 0.35
axA.annotate('', xy=(gx + 2.6, gy), xytext=(gx, gy),
             arrowprops=dict(arrowstyle='->', lw=1.1, color=C_MUTED))
axA.annotate('', xy=(gx, gy + 2.0), xytext=(gx, gy),
             arrowprops=dict(arrowstyle='->', lw=1.1, color=C_MUTED))
axA.text(gx + 2.65, gy - 0.15, r'$\theta_i$', fontsize=10)
axA.text(gx - 0.15, gy + 2.05, r'$\theta_j$', fontsize=10)
for t in [0.55, 1.25, 2.0]:
    axA.plot(gx + t, gy, 'o', color='#2a5ea0', markersize=5.5, zorder=3)
for t in [0.5, 1.1, 1.65]:
    axA.plot(gx, gy + t, 'o', color='#2a5ea0', markersize=5.5, zorder=3)
for (dx, dy) in [(0.7, 0.45), (1.3, 0.8), (1.9, 0.5), (0.6, 1.3),
                 (1.5, 1.4), (2.15, 1.1), (1.0, 1.05)]:
    axA.plot(gx + dx, gy + dy, 'x', color='#c23030', markersize=9, mew=2.2, zorder=4)
axA.text(gx + 1.3, 2.65, 'Test', fontsize=10.5, ha='center', fontweight='bold')

# Minimal legend
axA.plot(5.4, 0.2, 'o', color='#2a5ea0', markersize=6)
axA.text(5.55, 0.2, 'train', fontsize=9, va='center')
axA.plot(6.55, 0.2, 'x', color='#c23030', markersize=8, mew=2)
axA.text(6.7, 0.2, 'test (unseen combo)', fontsize=9, va='center')

# Panel B: architecture
axB = fig.add_subplot(gs[1])
axB.set_xlim(0, 13.5)
axB.set_ylim(0, 7.0)
axB.axis('off')

axB.text(0.05, 6.6, r'(B)  CoGATE: factored gate $\times$ LoRA, base policy frozen',
         fontsize=12, fontweight='bold')

# Inputs
obs_c = rbox(axB, 0.2, 5.1, 1.4, 0.7, C_INPUT, r'state  $s$', fontsize=11, fontweight='bold')
theta_c = rbox(axB, 0.2, 2.2, 1.4, 0.7, C_INPUT, r'$\boldsymbol{\theta}$', fontsize=12, fontweight='bold')
axB.text(0.9, 1.95, 'physics params', fontsize=8.7, ha='center', style='italic', color='#555')

# Frozen base MLP: three layers
lx_list = [2.8, 5.1, 7.4]
ly = 4.85
lw, lh = 1.7, 1.1
axB.text(5.8, 6.05, r'Base policy (frozen)',
         fontsize=10.8, ha='center', color='#1a355b', fontweight='bold')
for i, x in enumerate(lx_list):
    rbox(axB, x, ly, lw, lh, C_FROZEN, fr'$W^{{({i+1})}}$', fontsize=11, fontweight='bold')

arrow(axB, (obs_c[0] + 0.7, obs_c[1]), (lx_list[0], ly + lh / 2), lw=1.6)
for i in range(len(lx_list) - 1):
    arrow(axB, (lx_list[i] + lw, ly + lh / 2), (lx_list[i + 1], ly + lh / 2), lw=1.6)

out_c = rbox(axB, 9.8, ly + 0.05, 1.4, 1.0, C_OUT, r'action  $a$', fontsize=11, fontweight='bold')
arrow(axB, (lx_list[-1] + lw, ly + lh / 2), (out_c[0] - 0.7, out_c[1]), lw=1.6)

# injection + nodes
plus_nodes = []
for x in lx_list:
    px, py = x + lw / 2, ly - 0.4
    circ = Circle((px, py), 0.18, facecolor='white', edgecolor='#8a2a2a', lw=1.4, zorder=4)
    axB.add_patch(circ)
    axB.text(px, py, r'$+$', fontsize=12, ha='center', va='center', fontweight='bold', color='#8a2a2a')
    plus_nodes.append((px, py))
    arrow(axB, (px, py + 0.18), (px, ly), color='#8a2a2a', lw=1.1)

# Factored gate: single block with conceptual product
gate_x = 2.7
gate_w = 2.4
gate_h = 1.4
gate_y = 1.1
rbox(axB, gate_x, gate_y, gate_w, gate_h, C_GATE,
     r'$g(\boldsymbol{\theta})=\prod_i \sigma_i(\theta_i)$',
     fontsize=11.5)
axB.text(gate_x + gate_w / 2, gate_y + gate_h + 0.25, 'Factored gate (one factor per axis)',
         fontsize=9.7, ha='center', color='#7a4a00', fontweight='bold')

# theta -> gate
arrow(axB, (theta_c[0] + 0.7, theta_c[1]), (gate_x, gate_y + gate_h / 2), lw=1.2)

# LoRA: two blocks A, B + gate channel in between (conceptual)
lora_x = 6.5
A_y = 2.4
B_y = 1.1
h_la = 0.7
lora_w = 1.5
rbox(axB, lora_x, A_y, lora_w, h_la, C_LORA, r'$A$', fontsize=12, fontweight='bold')
rbox(axB, lora_x, B_y, lora_w, h_la, C_LORA, r'$B$', fontsize=12, fontweight='bold')
axB.text(lora_x + lora_w / 2, A_y + h_la + 0.25, 'LoRA',
         fontsize=10, ha='center', fontweight='bold', color='#8a2a2a')

# gate -> LoRA (gate multiplies channel dim)
arrow(axB, (gate_x + gate_w, gate_y + gate_h / 2),
      (lora_x, (A_y + B_y + h_la) / 2), color='#8a2a2a', lw=1.3)

# LoRA output -> injection points
branch_start = (lora_x + lora_w / 2, B_y)
for i, (px, py) in enumerate(plus_nodes):
    rad = 0.0 if i == 1 else (-0.18 if i == 0 else 0.18)
    arrow(axB, branch_start, (px, py), color='#8a2a2a', lw=1.0, rad=rad)

# Single explanatory sentence (no numbers)
axB.text(6.8, 0.3,
         r'At test time, an unseen combination $(\theta_i,\theta_j)$ is handled by $\sigma_i(\theta_i)\cdot\sigma_j(\theta_j)$.',
         fontsize=9.5, ha='center', style='italic', color='#333')

for outdir in [OUTDIR_PAPER, OUTDIR_ROOT]:
    os.makedirs(outdir, exist_ok=True)
    plt.savefig(os.path.join(outdir, 'cogate_overview.pdf'), bbox_inches='tight', pad_inches=0.05)
    plt.savefig(os.path.join(outdir, 'cogate_overview.png'), bbox_inches='tight', pad_inches=0.05, dpi=200)
    print('saved:', os.path.join(outdir, 'cogate_overview.pdf'))
