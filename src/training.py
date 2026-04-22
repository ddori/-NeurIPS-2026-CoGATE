"""Training functions: BC, 2-phase TIDE, few-shot calibration."""
import math, copy
import torch
import torch.nn.functional as F
import torch.optim as optim


def train_bc(model, S, A, T, n_epochs=200, bs=512, lr=1e-3, cond=True, device="cpu"):
    """Standard behavioral cloning."""
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    n = len(S); best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=device)
        el = nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            pred = model(S[idx], T[idx]) if cond else model(S[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(model.state_dict()))
    if best[1]: model.load_state_dict(best[1])
    return best[0]


def train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                        ep_body=150, ep_env=150, ep_joint=80,
                        bs=512, lr=1e-3, device="cpu"):
    """TIDE two-phase training (TIC-motivated):
    Phase A: Body module on source data (motor skills)
    Phase B: Env module on multi-theta data (physics calibration)
    Phase C: Joint fine-tune
    """
    # Phase A: body only
    for p in tide.env_params():
        p.requires_grad = False
    opt = optim.AdamW(filter(lambda p: p.requires_grad, tide.parameters()),
                      lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_body)
    n_src = len(S_src)
    for ep in range(ep_body):
        perm = torch.randperm(n_src, device=device)
        for i in range(0, n_src, bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(tide(S_src[idx], T_src[idx]), A_src[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(tide.parameters(), 1.0)
            opt.step()
        sch.step()

    # Phase B: env module only + affine consistency regularization
    for p in tide.parameters(): p.requires_grad = False
    for p in tide.env_params(): p.requires_grad = True
    opt = optim.AdamW(filter(lambda p: p.requires_grad, tide.parameters()),
                      lr=lr * 0.5, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_env)
    n_all = len(S_all); best = (1e9, None)

    # Pre-compute unique theta values for affine reg (handles 1D and multi-D)
    if T_all.dim() == 1 or (T_all.dim() == 2 and T_all.shape[1] == 1):
        T_unique = torch.unique(T_all.view(-1, 1), dim=0)  # [K, 1]
    else:
        T_unique = torch.unique(T_all, dim=0)  # [K, d_theta]
    lam_affine = 0.1  # affine consistency weight

    for ep in range(ep_env):
        perm = torch.randperm(n_all, device=device)
        el = nb = 0
        for i in range(0, n_all, bs):
            idx = perm[i:i+bs]
            pred = tide(S_all[idx], T_all[idx])
            loss = F.mse_loss(pred, A_all[idx])

            # Affine consistency: for pairs of thetas, check that
            # pi(s, theta2) ~ alpha * pi(s, theta1) + beta
            if len(T_unique) >= 2 and ep % 3 == 0:
                # Sample a pair of thetas
                ij = torch.randint(len(T_unique), (2,))
                ti, tj = T_unique[ij[0]], T_unique[ij[1]]
                if not torch.equal(ti, tj):
                    # Use a small subset of states
                    sub = idx[:min(64, len(idx))]
                    s_sub = S_all[sub]
                    t1 = ti.unsqueeze(0).expand(len(sub), -1)
                    t2 = tj.unsqueeze(0).expand(len(sub), -1)
                    with torch.no_grad():
                        p1 = tide(s_sub, t1)
                    p2 = tide(s_sub, t2)
                    # Least-squares fit: p2 ~ alpha * p1 + beta
                    p1d = p1.detach()
                    ones = torch.ones(len(sub), 1, device=device)
                    X = torch.cat([p1d, ones], -1)  # [N, ad+1]
                    # Solve per action dim
                    sol = torch.linalg.lstsq(X, p2.detach()).solution  # [ad+1, ad]
                    p2_hat = X @ sol
                    loss_aff = F.mse_loss(p2, p2_hat.detach())
                    loss = loss + lam_affine * loss_aff

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(tide.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(tide.state_dict()))
    if best[1]: tide.load_state_dict(best[1])

    # Phase C: joint
    for p in tide.parameters(): p.requires_grad = True
    opt = optim.AdamW(tide.parameters(), lr=lr * 0.1, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_joint)
    best_c = (1e9, None)
    for ep in range(ep_joint):
        perm = torch.randperm(n_all, device=device)
        el = nb = 0
        for i in range(0, n_all, bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(tide(S_all[idx], T_all[idx]), A_all[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(tide.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best_c[0]: best_c = (avg, copy.deepcopy(tide.state_dict()))
    if best_c[1]: tide.load_state_dict(best_c[1])
    return best_c[0]

# Backward compatibility alias
train_film_twophase = train_tide_twophase


def calibrate_env_module(model, S, A, T, n_epochs=150, bs=256,
                         lr_env=1e-3, lr_body=1e-5, device="cpu"):
    """TIDE few-shot calibration: mostly update env module, barely touch body."""
    fm = copy.deepcopy(model)
    opt = optim.AdamW([
        {"params": fm.env_params(), "lr": lr_env},
        {"params": fm.body_params(), "lr": lr_body},
    ], weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(fm(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def calibrate_tide_fast(model, S, A, T, n_epochs=30, bs=256,
                        lr=5e-3, device="cpu"):
    """TIDE v2 fast calibration: ONLY update ~1.5K affine bias + context params.
    Body is 100% frozen. High lr because very few params.
    This is the key advantage: baselines must fine-tune ~240K params with same budget."""
    fm = copy.deepcopy(model)
    # Freeze everything
    for p in fm.parameters():
        p.requires_grad = False
    # Unfreeze only fast-adapt params
    for p in fm.fast_adapt_params():
        p.requires_grad = True
    opt = optim.AdamW(filter(lambda p: p.requires_grad, fm.parameters()),
                      lr=lr, weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(fm(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def fewshot_finetune(model, S, A, T, n_epochs=150, bs=256,
                     lr=1e-3, cond=True, device="cpu"):
    """Generic few-shot fine-tune for ANY model (baselines).
    All parameters updated with same LR -- no body/env distinction."""
    fm = copy.deepcopy(model)
    opt = optim.AdamW(fm.parameters(), lr=lr, weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            pred = fm(S[idx], T[idx]) if cond else fm(S[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def calibrate_lora(model, S, A, n_epochs=30, bs=256, lr=5e-3, device="cpu"):
    """LoRA few-shot calibration: freeze base, only tune LoRA params."""
    fm = copy.deepcopy(model)
    for p in fm.parameters():
        p.requires_grad = False
    for p in fm.lora_params():
        p.requires_grad = True
    opt = optim.AdamW(fm.lora_params(), lr=lr, weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(fm(S[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def train_context_lora(model, S, A, T, n_epochs=200, bs=512, lr=1e-3, device="cpu"):
    """Train ContextLoRA adapt params (gates+LoRA) on multi-env data.
    Base network must be pre-trained and is frozen."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.adapt_params():
        p.requires_grad = True
    opt = optim.AdamW(model.adapt_params(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    n = len(S); best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=device)
        el = nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(model(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(model.state_dict()))
    if best[1]: model.load_state_dict(best[1])
    # Restore requires_grad
    for p in model.parameters():
        p.requires_grad = True
    return best[0]


def calibrate_context_lora(model, S, A, T, n_epochs=30, bs=256, lr=5e-3, device="cpu"):
    """Few-shot calibration for ContextLoRA: fine-tune ctx+gates+LoRA."""
    fm = copy.deepcopy(model)
    for p in fm.parameters():
        p.requires_grad = False
    for p in fm.adapt_params():
        p.requires_grad = True
    opt = optim.AdamW(fm.adapt_params(), lr=lr, weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            loss = F.mse_loss(fm(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def calibrate_affine(model, S_fs, A_fs, T_fs, cond=True, device="cpu"):
    """Literal affine calibration: a_new = diag(alpha) * pi(s) + beta.

    Directly implements TIC theory: when dB/dtheta=0,
    optimal policy transfer is affine. Only 2*action_dim parameters.
    Uses closed-form least-squares -- no gradient descent needed.
    """
    import numpy as np
    with torch.no_grad():
        pred = model(S_fs, T_fs) if cond else model(S_fs)
    pred_np = pred.cpu().numpy()
    tgt_np = A_fs.cpu().numpy()
    ad = pred_np.shape[1]
    alpha = np.ones(ad)
    beta = np.zeros(ad)
    for i in range(ad):
        X = np.column_stack([pred_np[:, i], np.ones(len(pred_np))])
        sol, _, _, _ = np.linalg.lstsq(X, tgt_np[:, i], rcond=None)
        alpha[i] = sol[0]
        beta[i] = sol[1]

    # Wrap model with affine transform
    import types
    fm = copy.deepcopy(model)
    fm._affine_alpha = torch.FloatTensor(alpha).to(device)
    fm._affine_beta = torch.FloatTensor(beta).to(device)
    fm._orig_forward = fm.forward
    fm._cond = cond

    def affine_forward(self, s, t=None):
        with torch.no_grad():
            base = self._orig_forward(s, t) if self._cond else self._orig_forward(s)
        return base * self._affine_alpha + self._affine_beta

    fm.forward = types.MethodType(affine_forward, fm)
    return fm, alpha, beta
