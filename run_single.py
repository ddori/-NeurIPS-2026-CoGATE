#!/usr/bin/env python3
"""Quick single-environment test for TIDE v2 validation."""
import os, sys, io, time, json, warnings, copy, traceback
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cpu")

from src.configs import ENV_CONFIGS
from src.envs import env_dims, train_expert, eval_ppo, collect_demos
from src.models import TIDEPolicy, ConcatPolicy, PlainPolicy, HyperNetPolicy
from src.training import (train_bc, train_tide_twophase, calibrate_tide_fast,
                          fewshot_finetune)

# Pick environment from command line or default to Pendulum-Gravity
ENV_KEY = sys.argv[1] if len(sys.argv) > 1 else "Pendulum-Gravity"
cfg = ENV_CONFIGS[ENV_KEY]
print(f"=== {ENV_KEY}: {cfg['desc']} ===")

od, ad, lo, hi = env_dims(cfg)
print(f"obs={od} act={ad}")

# Phase 1: Experts
print("\n[1] PPO Experts")
all_train = [cfg["src"]] + cfg["train_thetas"]
all_test = cfg["test_thetas"]
all_thetas = list(set(all_train + all_test))

experts = {}
for v in sorted(all_thetas, key=lambda x: abs(x)):
    t0 = time.time()
    ppo = train_expert(cfg, v, DEVICE)
    mu, sd = eval_ppo(ppo, cfg, v, n_ep=10)
    experts[v] = ppo
    dt = time.time() - t0
    print(f"  theta={v:.2f} -> {mu:.1f}+/-{sd:.1f} ({dt:.0f}s)")

# Phase 2: Collect demos & train
print("\n[2] Training")
all_S, all_A, all_T = [], [], []
for v in all_train:
    ss, aa = collect_demos(experts[v], cfg, v, n_ep=50)
    all_S.append(ss); all_A.append(aa)
    all_T.append(np.full(len(ss), v))

S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
theta_raw = np.concatenate(all_T)
tnorm = (float(theta_raw.mean()), float(theta_raw.std()) + 1e-8)
T_all = torch.FloatTensor((theta_raw - tnorm[0]) / tnorm[1]).unsqueeze(-1).to(DEVICE)

S_src = torch.FloatTensor(all_S[0]).to(DEVICE)
A_src = torch.FloatTensor(all_A[0]).to(DEVICE)
T_src = torch.full((len(all_S[0]), 1), (cfg["src"] - tnorm[0]) / tnorm[1], device=DEVICE)

EP = 150

print("  Concat-theta...", end=" ", flush=True)
concat = ConcatPolicy(od, ad).to(DEVICE)
l = train_bc(concat, S_all, A_all, T_all, n_epochs=EP, cond=True, device=DEVICE)
print(f"loss={l:.6f}")

print("  TIDE (2-phase)...", end=" ", flush=True)
tide = TIDEPolicy(od, ad).to(DEVICE)
l = train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                        ep_body=100, ep_env=100, ep_joint=50,
                        bs=512, lr=1e-3, device=DEVICE)
print(f"loss={l:.6f}")

n_fast = tide.n_fast_adapt()
n_total = sum(p.numel() for p in tide.parameters())
n_concat = sum(p.numel() for p in concat.parameters())
print(f"\n  TIDE fast-adapt: {n_fast} params ({100*n_fast/n_total:.1f}% of {n_total})")
print(f"  Concat total: {n_concat} params")

# Phase 3: Few-shot comparison with limited budget
FS_EPOCHS = 30
print(f"\n[3] Few-shot ({FS_EPOCHS} epochs, fair)")

def mk_fn(model, method, theta_val):
    cond = method in ("TIDE", "Concat-theta", "Concat", "HyperNet")
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            if cond:
                tn = (theta_val - tnorm[0]) / tnorm[1]
                t = torch.FloatTensor([[tn]]).to(DEVICE)
                a = model(s, t)
            else:
                a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def eval_fn(fn, val, n_ep=20):
    from src.envs import make_env
    env = make_env(cfg, val)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

eval_thetas = cfg["test_thetas"]

# Data efficiency curve
eff_eps = [1, 3, 5, 10, 20]
print(f"\n{'Eps':<6} {'Oracle':>10} {'TIDE':>10} {'Concat+FS':>10} {'Gap':>10}")
print("-" * 50)

for n_fs in eff_eps:
    tide_scores = []
    concat_scores = []
    oracle_scores = []

    for v in eval_thetas:
        # Oracle
        orc_mu, _ = eval_ppo(experts[v], cfg, v, n_ep=10)
        oracle_scores.append(orc_mu)

        # Few-shot data
        ss, aa = collect_demos(experts[v], cfg, v, n_ep=n_fs)
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn_v = (v - tnorm[0]) / tnorm[1]
        Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)

        # TIDE fast calibration (~10K params)
        fm_t = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                   lr=5e-3, device=DEVICE)
        fn_t = mk_fn(fm_t, "TIDE", v)
        mu_t, _ = eval_fn(fn_t, v, n_ep=10)
        tide_scores.append(mu_t)

        # Concat+FS (~240K params, same budget)
        fm_c = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                lr=1e-3, cond=True, device=DEVICE)
        fn_c = mk_fn(fm_c, "Concat-theta", v)
        mu_c, _ = eval_fn(fn_c, v, n_ep=10)
        concat_scores.append(mu_c)

        del fm_t, fm_c, Sf, Af, Tf

    orc = np.mean(oracle_scores)
    t = np.mean(tide_scores)
    c = np.mean(concat_scores)
    win = "<<" if t > c else ""
    print(f"{n_fs:<6} {orc:>10.1f} {t:>10.1f} {c:>10.1f} {t-c:>+10.1f} {win}")

print(f"\nDone in {time.time():.0f}s")
