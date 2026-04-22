"""Neural network architectures for TIC experiments.

Key design: TIDE (TIC-Informed Decomposition for Environment Transfer)
  - Body Module (backbone): l1, l2, l3, ln1, ln2, ln3 -- invariant motor skills
  - Env Module (affine modulation): e1, e2, e3, ctx, out -- physics-dependent calibration

The affine modulation layers apply gamma(c)*x + beta(c), which is theoretically
motivated by TIC: when dB/dtheta=0, the optimal policy shift is affine.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AffineModLayer(nn.Module):
    """Affine modulation: gamma(c) * x + beta(c). Initialized near-identity."""
    def __init__(self, fd, cd):
        super().__init__()
        self.g = nn.Linear(cd, fd)
        self.b = nn.Linear(cd, fd)
        nn.init.zeros_(self.g.weight); nn.init.ones_(self.g.bias)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x, c):
        return self.g(c) * x + self.b(c)


class TIDEPolicy(nn.Module):
    """TIDE: TIC-Informed Decomposition for Environment Transfer.

    Body module (frozen at transfer): backbone layers that encode motor skills.
    Env module (adapted via few-shot): affine modulation + context encoder for physics calibration.

    When factored=True and d_theta>1: each theta dimension gets its own encoder,
    and their outputs are combined via element-wise product (multiplicative composition).
    This enables compositional generalization to unseen parameter combinations.
    """
    def __init__(self, od, ad, h=256, ch=64, d_theta=1, factored=False):
        super().__init__()
        self._factored = factored and d_theta > 1
        self._d_theta = d_theta
        # === Env Module: context encoder ===
        if self._factored:
            # Factored: one encoder per theta dimension, multiplicative composition
            self.ctx_factors = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(1, ch), nn.ELU(),
                    nn.Linear(ch, ch), nn.ELU(),
                    nn.Linear(ch, ch)
                ) for _ in range(d_theta)
            ])
        else:
            self.ctx = nn.Sequential(
                nn.Linear(d_theta, ch), nn.ELU(),
                nn.Linear(ch, ch), nn.ELU(),
                nn.Linear(ch, ch)
            )
        # === Body Module: backbone ===
        self.l1 = nn.Linear(od, h)
        self.l2 = nn.Linear(h, h)
        self.l3 = nn.Linear(h, h)
        self.ln1 = nn.LayerNorm(h)
        self.ln2 = nn.LayerNorm(h)
        self.ln3 = nn.LayerNorm(h)
        # === Env Module: affine modulation layers ===
        self.e1 = AffineModLayer(h, ch)
        self.e2 = AffineModLayer(h, ch)
        self.e3 = AffineModLayer(h, ch)
        # === Output (part of env module for adaptability) ===
        self.out = nn.Linear(h, ad)

    def forward(self, s, t):
        if self._factored:
            c = self.ctx_factors[0](t[:, 0:1])
            for i in range(1, self._d_theta):
                c = c * self.ctx_factors[i](t[:, i:i+1])
        else:
            c = self.ctx(t)
        x = F.elu(self.ln1(self.l1(s)))
        x = self.e1(x, c)
        r = x
        x = F.elu(self.ln2(self.l2(x)))
        x = self.e2(x, c)
        x = x + r
        r = x
        x = F.elu(self.ln3(self.l3(x)))
        x = self.e3(x, c)
        x = x + r
        return self.out(x)

    def body_params(self):
        """Parameters of the body module (invariant motor skills)."""
        return [p for n, p in self.named_parameters()
                if not any(k in n for k in ["e1","e2","e3","ctx","out"])]

    def env_params(self):
        """Parameters of the env module (physics-dependent calibration)."""
        return [p for n, p in self.named_parameters()
                if any(k in n for k in ["e1","e2","e3","ctx","out"])]

    def fast_adapt_params(self):
        """Minimal param set for few-shot calibration (~1.5K params).
        Only affine modulation biases + context encoder -- NOT backbone."""
        return [p for n, p in self.named_parameters()
                if any(k in n for k in ["e1.g.bias","e1.b.bias",
                                         "e2.g.bias","e2.b.bias",
                                         "e3.g.bias","e3.b.bias",
                                         "ctx","ctx_factors"])]

    def n_fast_adapt(self):
        """Count of fast-adapt parameters."""
        return sum(p.numel() for p in self.fast_adapt_params())


# Backward compatibility alias
FiLMPolicy = TIDEPolicy


class ConcatPolicy(nn.Module):
    def __init__(self, od, ad, h=256, d_theta=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od+d_theta, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, ad)
        )
    def forward(self, s, t):
        return self.net(torch.cat([s, t], -1))


class PlainPolicy(nn.Module):
    def __init__(self, od, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, ad)
        )
    def forward(self, s):
        return self.net(s)


class LoRALayer(nn.Module):
    """Low-Rank Adaptation: ΔW = A·B where A: d_in×r, B: r×d_out.
    Initialized so ΔW=0 (B=0), preserving the base network at init."""
    def __init__(self, d_in, d_out, rank=4):
        super().__init__()
        self.A = nn.Parameter(torch.randn(d_in, rank) / (d_in ** 0.5))
        self.B = nn.Parameter(torch.zeros(rank, d_out))

    def forward(self, x):
        return x @ self.A @ self.B


class LoRAPolicy(nn.Module):
    """Policy with LoRA adapters for parameter-efficient transfer.

    Base network: 3-layer MLP with LayerNorm and residual connections
    (identical backbone to TIDEPolicy).
    LoRA adapters: low-rank corrections added to each linear layer.
    At init, LoRA output is zero → policy = base network exactly.

    Theoretical motivation: physics parameter changes induce policy weight
    shifts that lie in a low-rank subspace. LoRA directly parameterizes
    this subspace, more expressive than affine modulation (FiLM/TIDE).
    """
    def __init__(self, od, ad, h=256, rank=4):
        super().__init__()
        self.rank = rank
        # Base network (same backbone as TIDEPolicy)
        self.l1 = nn.Linear(od, h)
        self.l2 = nn.Linear(h, h)
        self.l3 = nn.Linear(h, h)
        self.ln1 = nn.LayerNorm(h)
        self.ln2 = nn.LayerNorm(h)
        self.ln3 = nn.LayerNorm(h)
        self.out = nn.Linear(h, ad)
        # LoRA adapters
        self.lora1 = LoRALayer(od, h, rank)
        self.lora2 = LoRALayer(h, h, rank)
        self.lora3 = LoRALayer(h, h, rank)
        self.lora_out = LoRALayer(h, ad, rank)

    def forward(self, s):
        x = F.elu(self.ln1(self.l1(s) + self.lora1(s)))
        r = x
        x = F.elu(self.ln2(self.l2(x) + self.lora2(x)))
        x = x + r
        r = x
        x = F.elu(self.ln3(self.l3(x) + self.lora3(x)))
        x = x + r
        return self.out(x) + self.lora_out(x)

    def base_params(self):
        """Base network parameters (frozen during adaptation)."""
        return [p for n, p in self.named_parameters() if "lora" not in n]

    def lora_params(self):
        """LoRA adapter parameters (tuned during adaptation)."""
        return [p for n, p in self.named_parameters() if "lora" in n]

    def n_lora_params(self):
        return sum(p.numel() for p in self.lora_params())

    def n_base_params(self):
        return sum(p.numel() for p in self.base_params())


class FactoredGate(nn.Module):
    """Factored multiplicative gate: g(θ) = Π_i σ(w_i · θ_i + b_i).
    Each theta dimension contributes independently → compositional generalization.
    If θ_i=a was seen and θ_j=b was seen, then (a,b) produces g_i(a)·g_j(b)
    even if (a,b) was never seen together during training.
    """
    def __init__(self, d_theta, rank):
        super().__init__()
        # Per-dimension: scalar θ_i → rank-dim gate factor
        self.factors = nn.ModuleList([nn.Linear(1, rank) for _ in range(d_theta)])

    def forward(self, t):
        # t: [B, d_theta]
        g = torch.sigmoid(self.factors[0](t[:, 0:1]))
        for i in range(1, len(self.factors)):
            g = g * torch.sigmoid(self.factors[i](t[:, i:i+1]))
        return g


class AdditiveGate(nn.Module):
    """Factored additive gate: g(θ) = σ(Σ_i (w_i · θ_i + b_i)).
    Per-dimension factors are summed (inside sigmoid) instead of multiplied.
    Same factored structure as FactoredGate but additive composition.
    """
    def __init__(self, d_theta, rank):
        super().__init__()
        self.factors = nn.ModuleList([nn.Linear(1, rank) for _ in range(d_theta)])

    def forward(self, t):
        # Sum pre-sigmoid contributions, then apply sigmoid once
        g = self.factors[0](t[:, 0:1])
        for i in range(1, len(self.factors)):
            g = g + self.factors[i](t[:, i:i+1])
        return torch.sigmoid(g)


class MLPGate(nn.Module):
    """Factored MLP gate: g(θ) = Π_i σ(MLP_i(θ_i)).
    More expressive per-dimension function than linear sigmoid.
    Each factor uses a small 2-layer MLP: θ_i → hidden → rank.
    Ablation for Q4: does more expressive per-dim function help?
    """
    def __init__(self, d_theta, rank, hidden=16):
        super().__init__()
        self.factors = nn.ModuleList([
            nn.Sequential(nn.Linear(1, hidden), nn.ELU(), nn.Linear(hidden, rank))
            for _ in range(d_theta)
        ])

    def forward(self, t):
        g = torch.sigmoid(self.factors[0](t[:, 0:1]))
        for i in range(1, len(self.factors)):
            g = g * torch.sigmoid(self.factors[i](t[:, i:i+1]))
        return g


class JointGate(nn.Module):
    """Joint linear gate: g(θ) = σ(W·θ + b). No factored structure.
    W ∈ R^{rank × d_theta}, so the full θ vector is mixed before gating.
    This is the ablation baseline: same param count but no compositional structure.
    """
    def __init__(self, d_theta, rank):
        super().__init__()
        self.linear = nn.Linear(d_theta, rank)

    def forward(self, t):
        return torch.sigmoid(self.linear(t))


class ContextLoRAPolicy(nn.Module):
    """LoRA with context-gated adaptation: ΔW = A · diag(g(θ)) · B

    v3: Factored multiplicative gates for compositional generalization.
    g(θ) = Π_i σ(w_i · θ_i + b_i) — each theta dim contributes independently.

    Training:
      Phase 1: Train base on multi-env data (unconditioned BC)
      Phase 2: Freeze base, train gates+LoRA on multi-env data (conditioned)
    Transfer:
      Zero-shot: input θ → factored gates → adapted policy
      Few-shot: fine-tune gates+LoRA on target data

    gate_type: 'factored' (default) or 'joint' (ablation baseline).
    """
    def __init__(self, od, ad, h=256, rank=4, d_theta=2, gate_type='factored'):
        super().__init__()
        self.rank = rank
        self._d_theta = d_theta
        self._gate_type = gate_type
        # Base network (same backbone)
        self.l1 = nn.Linear(od, h)
        self.l2 = nn.Linear(h, h)
        self.l3 = nn.Linear(h, h)
        self.ln1 = nn.LayerNorm(h)
        self.ln2 = nn.LayerNorm(h)
        self.ln3 = nn.LayerNorm(h)
        self.out = nn.Linear(h, ad)
        # Gates
        gate_map = {'factored': FactoredGate, 'joint': JointGate, 'additive': AdditiveGate, 'mlp': MLPGate}
        GateClass = gate_map[gate_type]
        self.gate1 = GateClass(d_theta, rank)
        self.gate2 = GateClass(d_theta, rank)
        self.gate3 = GateClass(d_theta, rank)
        self.gate_out = GateClass(d_theta, rank)
        # LoRA adapters
        self.lora1_A = nn.Parameter(torch.randn(od, rank) / (od ** 0.5))
        self.lora1_B = nn.Parameter(torch.zeros(rank, h))
        self.lora2_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora2_B = nn.Parameter(torch.zeros(rank, h))
        self.lora3_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora3_B = nn.Parameter(torch.zeros(rank, h))
        self.lora_out_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora_out_B = nn.Parameter(torch.zeros(rank, ad))

    def forward(self, s, t=None):
        if t is not None:
            g1 = self.gate1(t)
            g2 = self.gate2(t)
            g3 = self.gate3(t)
            g_out = self.gate_out(t)
        else:
            g1 = g2 = g3 = g_out = torch.zeros(s.shape[0], self.rank, device=s.device)
        # Layer 1
        lora1 = (s @ self.lora1_A) * g1 @ self.lora1_B
        x = F.elu(self.ln1(self.l1(s) + lora1))
        r = x
        # Layer 2
        lora2 = (x @ self.lora2_A) * g2 @ self.lora2_B
        x = F.elu(self.ln2(self.l2(x) + lora2))
        x = x + r; r = x
        # Layer 3
        lora3 = (x @ self.lora3_A) * g3 @ self.lora3_B
        x = F.elu(self.ln3(self.l3(x) + lora3))
        x = x + r
        # Output
        lora_out = (x @ self.lora_out_A) * g_out @ self.lora_out_B
        return self.out(x) + lora_out

    def base_params(self):
        return [p for n, p in self.named_parameters()
                if "lora" not in n and "gate" not in n]

    def adapt_params(self):
        """All adaptation params: gates + LoRA A,B."""
        return [p for n, p in self.named_parameters()
                if "lora" in n or "gate" in n]

    def gate_params(self):
        """Only gate params (for fine-tuning with frozen LoRA directions)."""
        return [p for n, p in self.named_parameters() if "gate" in n]

    def n_adapt_params(self):
        return sum(p.numel() for p in self.adapt_params())

    def n_base_params(self):
        return sum(p.numel() for p in self.base_params())

    def n_gate_params(self):
        return sum(p.numel() for p in self.gate_params())


class HyperNetPolicy(nn.Module):
    def __init__(self, od, ad, h=256, ch=64, d_theta=1):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(od, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
        )
        self.ctx = nn.Sequential(
            nn.Linear(d_theta, ch), nn.ELU(),
            nn.Linear(ch, ch), nn.ELU(),
            nn.Linear(ch, ch)
        )
        self.wg = nn.Linear(ch, h * ad)
        self.bg = nn.Linear(ch, ad)
        self.h = h; self.ad = ad

    def forward(self, s, t):
        f = self.trunk(s); c = self.ctx(t)
        W = self.wg(c).view(-1, self.ad, self.h)
        b = self.bg(c)
        return torch.bmm(W, f.unsqueeze(-1)).squeeze(-1) + b
