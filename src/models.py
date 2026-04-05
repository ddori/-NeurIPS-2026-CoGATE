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
    """
    def __init__(self, od, ad, h=256, ch=64):
        super().__init__()
        # === Env Module: context encoder ===
        self.ctx = nn.Sequential(
            nn.Linear(1, ch), nn.ELU(),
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
                                         "ctx"])]

    def n_fast_adapt(self):
        """Count of fast-adapt parameters."""
        return sum(p.numel() for p in self.fast_adapt_params())


# Backward compatibility alias
FiLMPolicy = TIDEPolicy


class ConcatPolicy(nn.Module):
    def __init__(self, od, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od+1, h), nn.ELU(), nn.LayerNorm(h),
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


class HyperNetPolicy(nn.Module):
    def __init__(self, od, ad, h=256, ch=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(od, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
        )
        self.ctx = nn.Sequential(
            nn.Linear(1, ch), nn.ELU(),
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
