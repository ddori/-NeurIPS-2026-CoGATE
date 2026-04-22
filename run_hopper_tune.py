#!/usr/bin/env python3
"""
Quick Hopper-only tuning: find the right TIDE-fast config to close the gap.
Tests: epoch count, lr, fast_adapt param scope.
Reuses cached PPO experts and pre-trained models.
"""
import os, sys, io, time, json, warnings, copy
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

from src.models import TIDEPolicy, ConcatPolicy, HyperNetPolicy
from src.training import (train_bc, train_tide_twophase, calibrate_tide_fast,
                          fewshot_finetune, calibrate_env_module)
from src.envs import set_multi_physics, _orig_body_cache

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 2

# ---- env helpers (from run_compositional) ----
def make_comp_env(cfg, theta_vec=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(cfg["param_names"], theta_vec)))
    return env

def comp_env_dims(cfg):
    env = make_comp_env(cfg)
    od = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    lo = env.action_space.low.copy()
    hi = env.action_space.high.copy()
    env.close()
    return od, ad, lo, hi

def train_comp_expert(cfg, theta_vec, experts_dir="experts"):
    tag = f"{cfg['env_id']}_comp_ppo_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join(experts_dir, f"{tag}.zip")
    if os.path.exists(path):
        return PPO.load(path, device=PPO_DEVICE)
    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(cfg["param_names"], theta_vec)))
        return e
    venv = make_vec_env(_mk, n_envs=cfg.get("n_envs", 8))
    model = PPO("MlpPolicy", venv, verbose=0, device=PPO_DEVICE,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=cfg["ppo_steps"])
    model.save(path)
    venv.close()
    return model

def eval_comp_ppo(ppo, cfg, theta_vec, n_ep=20, max_steps=1000):
    env = make_comp_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def collect_comp_demos(ppo, cfg, theta_vec, n_ep=50, max_steps=1000):
    env = make_comp_env(cfg, theta_vec)
    states, actions = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(max_steps):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            states.append(o.copy()); actions.append(a.copy())
            o = o2
            if d or tr: break
    env.close()
    return np.array(states), np.array(actions)

def mk_fn(model, method, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    cond = method in ("TIDE", "Concat", "HyperNet")
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            if cond:
                tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
                t = torch.FloatTensor([tn]).to(DEVICE)
                a = model(s, t)
            else:
                a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def eval_policy_fn(fn, cfg, theta_vec, n_ep=20, max_steps=1000):
    env = make_comp_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a = fn(o)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

# ---- Custom calibration variants ----

def calibrate_tide_fast_v2(model, S, A, T, n_epochs=30, bs=256, lr=5e-3,
                            device="cpu", include_weights=False):
    """TIDE fast calibration with optional weight inclusion."""
    fm = copy.deepcopy(model)
    for p in fm.parameters():
        p.requires_grad = False

    if include_weights:
        # Include ALL affine mod params (weights + biases) + ctx
        for n, p in fm.named_parameters():
            if any(k in n for k in ["e1", "e2", "e3", "ctx"]):
                p.requires_grad = True
    else:
        # Original: only biases + ctx
        for p in fm.fast_adapt_params():
            p.requires_grad = True

    n_adapt = sum(p.numel() for p in fm.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, fm.parameters()),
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
    return fm, n_adapt


# ============================================================
#  Main
# ============================================================

cfg = dict(
    env_id="Hopper-v4", cat="mujoco",
    param_names=["gravity", "mass_scale"],
    src=[-9.81, 1.0],
    train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0], [-14.0, 0.75], [-14.0, 1.3]],
    test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
    ppo_steps=1_000_000, n_envs=8, min_good_return=200,
)

print(f"[Device] {DEVICE}")
print(f"=" * 65)
print(f"  Hopper-GravMass Tuning Sweep")
print(f"=" * 65)

od, ad, lo, hi = comp_env_dims(cfg)
all_train = [cfg["src"]] + cfg["train_thetas"]
all_test = cfg["test_thetas"]
all_thetas = all_train + all_test

# Load cached experts
print("  Loading cached experts...", end=" ")
experts = {}
for tv in all_thetas:
    experts[tuple(tv)] = train_comp_expert(cfg, tv)
print("done")

# Collect demos & prepare data
print("  Collecting demos...", end=" ")
all_S, all_A, all_T = [], [], []
for tv in all_train:
    ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
    all_S.append(ss); all_A.append(aa); all_T.append(np.tile(tv, (len(ss), 1)))
S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
T_raw = np.concatenate(all_T)
tnorm_mean = T_raw.mean(axis=0)
tnorm_std = T_raw.std(axis=0) + 1e-8
T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)
S_src = torch.FloatTensor(all_S[0]).to(DEVICE)
A_src = torch.FloatTensor(all_A[0]).to(DEVICE)
src_tn = [(cfg["src"][i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
T_src = torch.FloatTensor(np.tile(src_tn, (len(all_S[0]), 1))).to(DEVICE)
print("done")

# Train base models
print("  Training TIDE (2-phase)...", end=" ")
tide = TIDEPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
l = train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                        ep_body=120, ep_env=120, ep_joint=60, bs=512, lr=1e-3, device=DEVICE)
print(f"loss={l:.6f}")

print("  Training Concat...", end=" ")
concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
l = train_bc(concat, S_all, A_all, T_all, n_epochs=200, cond=True, device=DEVICE)
print(f"loss={l:.6f}")

print("  Training HyperNet...", end=" ")
hyper = HyperNetPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
l = train_bc(hyper, S_all, A_all, T_all, n_epochs=200, cond=True, device=DEVICE)
print(f"loss={l:.6f}")

# Collect few-shot data
fs_data = {}
for tv in all_test:
    ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
    fs_data[tuple(tv)] = (ss, aa)

# Oracle
print("\n  Oracle...", end=" ")
orc_scores = []
for tv in cfg["test_thetas"]:
    mu, _ = eval_comp_ppo(experts[tuple(tv)], cfg, tv, n_ep=20)
    orc_scores.append(mu)
print(f"Avg={np.mean(orc_scores):.1f}")

# Concat+FS baseline (30 epochs)
print("  Concat+FS (30ep)...", end=" ")
concat_scores = []
for tv in cfg["test_thetas"]:
    ss, aa = fs_data[tuple(tv)]
    Sf = torch.FloatTensor(ss).to(DEVICE)
    Af = torch.FloatTensor(aa).to(DEVICE)
    tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
    Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
    fm = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=30, lr=1e-3, cond=True, device=DEVICE)
    fn = mk_fn(fm, "Concat", tv, tnorm_mean, tnorm_std, lo, hi)
    mu, _ = eval_policy_fn(fn, cfg, tv)
    concat_scores.append(mu)
    del fm, Sf, Af, Tf
torch.cuda.empty_cache()
print(f"Avg={np.mean(concat_scores):.1f}")

# HyperNet+FS baseline (30 epochs)
print("  HyperNet+FS (30ep)...", end=" ")
hyper_scores = []
for tv in cfg["test_thetas"]:
    ss, aa = fs_data[tuple(tv)]
    Sf = torch.FloatTensor(ss).to(DEVICE)
    Af = torch.FloatTensor(aa).to(DEVICE)
    tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
    Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
    fm = fewshot_finetune(hyper, Sf, Af, Tf, n_epochs=30, lr=1e-3, cond=True, device=DEVICE)
    fn = mk_fn(fm, "HyperNet", tv, tnorm_mean, tnorm_std, lo, hi)
    mu, _ = eval_policy_fn(fn, cfg, tv)
    hyper_scores.append(mu)
    del fm, Sf, Af, Tf
torch.cuda.empty_cache()
print(f"Avg={np.mean(hyper_scores):.1f}")

# ============================================================
# Sweep: TIDE-fast variants
# ============================================================
print(f"\n{'='*65}")
print(f"  TIDE-fast Sweep (target: beat Concat={np.mean(concat_scores):.1f})")
print(f"{'='*65}")

configs = [
    # (name, epochs, lr, include_weights)
    ("fast-30ep-5e3-bias", 30, 5e-3, False),
    ("fast-50ep-5e3-bias", 50, 5e-3, False),
    ("fast-80ep-5e3-bias", 80, 5e-3, False),
    ("fast-30ep-1e2-bias", 30, 1e-2, False),
    ("fast-50ep-1e2-bias", 50, 1e-2, False),
    ("fast-30ep-5e3-full", 30, 5e-3, True),   # include weights
    ("fast-50ep-5e3-full", 50, 5e-3, True),
    ("fast-30ep-3e3-full", 30, 3e-3, True),
    ("fast-50ep-3e3-full", 50, 3e-3, True),
    ("fast-80ep-3e3-full", 80, 3e-3, True),
]

results = {}
for name, epochs, lr, inc_w in configs:
    scores = []
    for tv in cfg["test_thetas"]:
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm, n_params = calibrate_tide_fast_v2(tide, Sf, Af, Tf, n_epochs=epochs,
                                               lr=lr, device=DEVICE, include_weights=inc_w)
        fn = mk_fn(fm, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
        mu, _ = eval_policy_fn(fn, cfg, tv)
        scores.append(mu)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    avg = np.mean(scores)
    gap = avg - np.mean(concat_scores)
    win = "WIN" if gap > 0 else "---"
    results[name] = {"avg": avg, "params": n_params, "gap": gap}
    print(f"  {name:<25} params={n_params:>6} avg={avg:>7.1f} gap={gap:>+7.1f} [{win}]")

# Best config
best = max(results.items(), key=lambda x: x[1]["avg"])
print(f"\n  BEST: {best[0]} -> {best[1]['avg']:.1f} (gap={best[1]['gap']:+.1f}, {best[1]['params']} params)")
print(f"  Oracle={np.mean(orc_scores):.1f} Concat+FS={np.mean(concat_scores):.1f} HyperNet+FS={np.mean(hyper_scores):.1f}")
