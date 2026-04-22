#!/usr/bin/env python3
"""
Compositional Generalization: 5D physics parameters.
Key claim: CL's factored gates generalize to unseen parameter COMBINATIONS,
while Concat/LoRA cannot extrapolate in combinatorial space.

Params: gravity, mass_scale, friction_scale, damping_scale, armature_scale
Train: center + single-axis variations (each axis seen individually)
Test: multi-axis combinations never seen during training
"""
import os, sys, io, time, json, warnings, copy, traceback, gc
import itertools
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_comp5d.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import ConcatPolicy, LoRAPolicy, ContextLoRAPolicy, PlainPolicy
from src.training import (train_bc, train_context_lora, calibrate_lora,
                          calibrate_context_lora, fewshot_finetune)
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5
BC_EPOCHS = 200
FS_EPOCHS = 30
FS_LR = 5e-3
SEED = 42

PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]

# Center (default) values
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]

# Per-axis variations: [low, center, high]
AXIS_VALUES = {
    "gravity":        [-6.0, -9.81, -14.0],
    "mass_scale":     [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0],
    "damping_scale":  [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

def make_train_thetas():
    """Train set: center + single-axis perturbations.
    Each axis value is seen, but only with all other axes at center.
    Total: 1 (center) + 5 axes * 2 (low,high) = 11 combos.
    """
    thetas = [CENTER[:]]  # center
    for i, pname in enumerate(PARAM_NAMES):
        vals = AXIS_VALUES[pname]
        for v in vals:
            if v == CENTER[i]:
                continue
            t = CENTER[:]
            t[i] = v
            thetas.append(t)
    return thetas

def make_test_thetas():
    """Test set: 2-axis and 3-axis combinations never seen in training.
    All individual axis values have been seen, but combinations are new.
    """
    thetas = []
    # 2-axis: pick 2 axes, set both to non-center
    axes = list(range(D_THETA))
    for i, j in itertools.combinations(axes, 2):
        vals_i = [v for v in AXIS_VALUES[PARAM_NAMES[i]] if v != CENTER[i]]
        vals_j = [v for v in AXIS_VALUES[PARAM_NAMES[j]] if v != CENTER[j]]
        # Pick one combo per pair (low_i, high_j) to keep test set manageable
        t = CENTER[:]
        t[i] = vals_i[0]  # low
        t[j] = vals_j[-1]  # high
        thetas.append(t)
    # 3-axis: a few specific combos
    # gravity-low + mass-high + friction-low
    t = CENTER[:]; t[0] = -6.0; t[1] = 1.3; t[2] = 0.5
    thetas.append(t)
    # gravity-high + damping-high + armature-low
    t = CENTER[:]; t[0] = -14.0; t[3] = 2.0; t[4] = 0.5
    thetas.append(t)
    # mass-low + friction-high + damping-low
    t = CENTER[:]; t[1] = 0.75; t[2] = 2.0; t[3] = 0.5
    thetas.append(t)

    return thetas


COMP_CONFIGS = {
    "HalfCheetah-5D": dict(
        env_id="HalfCheetah-v4",
        ppo_steps=1_000_000, n_envs=8,
    ),
    "Hopper-5D": dict(
        env_id="Hopper-v4",
        ppo_steps=1_000_000, n_envs=8,
    ),
    "Walker2d-5D": dict(
        env_id="Walker2d-v4",
        ppo_steps=1_000_000, n_envs=8,
    ),
}

# ============================================================
#  Helpers
# ============================================================

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def make_env(cfg, theta_vec=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec)))
    return env

def env_dims(cfg):
    env = make_env(cfg)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    lo, hi = env.action_space.low.copy(), env.action_space.high.copy()
    env.close()
    return od, ad, lo, hi

def train_expert(cfg, theta_vec):
    tag = f"{cfg['env_id']}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    if os.path.exists(path):
        return PPO.load(path, device=PPO_DEVICE)
    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec)))
        return e
    venv = make_vec_env(_mk, n_envs=cfg.get("n_envs", 8))
    model = PPO("MlpPolicy", venv, verbose=0, device=PPO_DEVICE,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=cfg["ppo_steps"])
    model.save(path); venv.close()
    return model

def eval_ppo(ppo, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def collect_demos(ppo, cfg, theta_vec, n_ep=50):
    env = make_env(cfg, theta_vec)
    ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy())
            o = o2
            if d or tr: break
    env.close()
    return np.array(ss), np.array(aa)

def eval_fn(fn, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def mk_fn_uncond(model, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            return model(s).squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(DEVICE)
            return model(s, t).squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def ts(tv):
    # Short string for 5D theta
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6:
            short = PARAM_NAMES[i][:3]
            changed.append(f"{short}={v}")
    return ",".join(changed) if changed else "center"

# ============================================================
#  Main experiment
# ============================================================

def run_env(ek, cfg):
    log(f"\n{'='*65}")
    log(f"  {ek}")
    log(f"{'='*65}")
    od, ad, lo, hi = env_dims(cfg)
    log(f"  obs={od} act={ad}")

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    all_thetas = train_thetas + test_thetas

    log(f"  Train: {len(train_thetas)} combos (center + single-axis)")
    log(f"  Test: {len(test_thetas)} combos (multi-axis, unseen combinations)")

    # === 1. PPO Experts ===
    log(f"\n  [1] PPO Experts ({len(all_thetas)} combos)")
    experts = {}
    for tv in all_thetas:
        log(f"    {ts(tv)}...", end=" ")
        ppo = train_expert(cfg, tv)
        mu, sd = eval_ppo(ppo, cfg, tv)
        experts[tuple(tv)] = ppo
        log(f"{mu:.1f}±{sd:.1f}")

    # === 2. Collect demos ===
    log(f"\n  [2] Collecting demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        if tv == CENTER:
            S_src, A_src = ss, aa

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)
    S_src_t = torch.FloatTensor(S_src).to(DEVICE)
    A_src_t = torch.FloatTensor(A_src).to(DEVICE)
    log(f"    Train: {len(S_all)} samples from {len(train_thetas)} combos")

    # Few-shot test data
    fs_data = {}
    for tv in test_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    # === 3. Train models ===
    log(f"\n  [3] Training models")
    set_seed(SEED)

    # CL-r4 (factored gates)
    log(f"    CL-r4 (factored gate, multi-env base)...", end=" ")
    cl4 = ContextLoRAPolicy(od, ad, rank=4, d_theta=D_THETA).to(DEVICE)
    for p in cl4.adapt_params(): p.requires_grad = False
    train_bc(cl4, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cl4.parameters(): p.requires_grad = True
    l2 = train_context_lora(cl4, S_all, A_all, T_all, n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"loss={l2:.6f} base={cl4.n_base_params()} adapt={cl4.n_adapt_params()} gate={cl4.n_gate_params()}")

    # CL-r8
    log(f"    CL-r8 (factored gate, multi-env base)...", end=" ")
    cl8 = ContextLoRAPolicy(od, ad, rank=8, d_theta=D_THETA).to(DEVICE)
    for p in cl8.adapt_params(): p.requires_grad = False
    train_bc(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cl8.parameters(): p.requires_grad = True
    l2 = train_context_lora(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"loss={l2:.6f} base={cl8.n_base_params()} adapt={cl8.n_adapt_params()} gate={cl8.n_gate_params()}")

    # Concat (multi-env, conditioned on theta)
    log(f"    Concat (multi-env)...", end=" ")
    concat_m = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat_m, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"loss={l:.6f} params={sum(p.numel() for p in concat_m.parameters())}")

    # LoRA-r4 (source-only base)
    log(f"    LoRA-r4 (source-only base)...", end=" ")
    lora4 = LoRAPolicy(od, ad, rank=4).to(DEVICE)
    for p in lora4.lora_params(): p.requires_grad = False
    l = train_bc(lora4, S_src_t, A_src_t, torch.zeros(len(S_src_t), 1, device=DEVICE),
                 n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in lora4.lora_params(): p.requires_grad = True
    log(f"loss={l:.6f} base={lora4.n_base_params()} lora={lora4.n_lora_params()}")

    # Plain (source-only, for Full-FT)
    log(f"    Plain (source-only base)...", end=" ")
    plain_m = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(plain_m, S_src_t, A_src_t, torch.zeros(len(S_src_t), 1, device=DEVICE),
                 n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    # === 4. Evaluate ===
    log(f"\n  [4] Zero-shot + Few-shot Evaluation")
    R = {}

    for tv in test_thetas:
        tk = ts(tv)

        # Oracle
        R.setdefault("Oracle", {})[tk] = eval_ppo(experts[tuple(tv)], cfg, tv)

        # CL zero-shot (no target data)
        for name, model in [("CL-r4-0", cl4), ("CL-r8-0", cl8)]:
            fn = mk_fn_cond(model, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(name, {})[tk] = eval_fn(fn, cfg, tv)

        # Concat zero-shot (just input new theta)
        fn = mk_fn_cond(concat_m, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("Concat-0", {})[tk] = eval_fn(fn, cfg, tv)

        # Few-shot
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        # CL few-shot
        for name, model in [("CL-r4", cl4), ("CL-r8", cl8)]:
            fm = calibrate_context_lora(model, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(name, {})[tk] = eval_fn(fn, cfg, tv)
            del fm

        # LoRA few-shot
        fm = calibrate_lora(lora4, Sf, Af, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        R.setdefault("LoRA-r4", {})[tk] = eval_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        # Concat few-shot
        fm = fewshot_finetune(concat_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=True, device=DEVICE)
        R.setdefault("Concat+FS", {})[tk] = eval_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
        del fm

        # Full-FT
        fm = fewshot_finetune(plain_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=False, device=DEVICE)
        R.setdefault("Full-FT", {})[tk] = eval_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        del Sf, Af, Tf
        log(f"    {tk}: Oracle={R['Oracle'][tk][0]:.0f} CL4-0={R['CL-r4-0'][tk][0]:.0f} CL8-0={R['CL-r8-0'][tk][0]:.0f} Cat-0={R['Concat-0'][tk][0]:.0f} | CL4={R['CL-r4'][tk][0]:.0f} CL8={R['CL-r8'][tk][0]:.0f} LoRA={R['LoRA-r4'][tk][0]:.0f} Cat={R['Concat+FS'][tk][0]:.0f} FT={R['Full-FT'][tk][0]:.0f}")

    torch.cuda.empty_cache(); gc.collect()

    # === 5. Print results ===
    test_keys = [ts(tv) for tv in test_thetas]
    methods_zs = ["Oracle", "CL-r4-0", "CL-r8-0", "Concat-0"]
    methods_fs = ["Oracle", "CL-r4", "CL-r8", "LoRA-r4", "Concat+FS", "Full-FT"]

    log(f"\n  === ZERO-SHOT (unseen combos, no target data) ===")
    log(f"  {'Method':<12}", end="")
    for tk in test_keys[:6]:
        log(f" {tk:>18}", end="")
    log(f" {'Avg':>10}")
    log(f"  {'-'*140}")
    for m in methods_zs:
        if m not in R: continue
        log(f"  {m:<12}", end="")
        for tk in test_keys[:6]:
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>12.1f}±{sd:<4.0f}", end="")
        avg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        log(f" {avg:>10.1f}")

    log(f"\n  === FEW-SHOT (20ep, {FS_EPOCHS} epochs) ===")
    log(f"  {'Method':<12}", end="")
    for tk in test_keys[:6]:
        log(f" {tk:>18}", end="")
    log(f" {'Avg':>10}")
    log(f"  {'-'*140}")
    pcounts = {"Oracle": "-", "CL-r4": f"{cl4.n_adapt_params()}", "CL-r8": f"{cl8.n_adapt_params()}",
               "LoRA-r4": f"{lora4.n_lora_params()}", "Concat+FS": "~138K", "Full-FT": "~137K"}
    for m in methods_fs:
        if m not in R: continue
        log(f"  {m:<12}", end="")
        for tk in test_keys[:6]:
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>12.1f}±{sd:<4.0f}", end="")
        avg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        log(f" {avg:>10.1f}")

    # Full test_keys table if more than 6
    if len(test_keys) > 6:
        log(f"\n  (remaining test combos)")
        for m in methods_fs:
            if m not in R: continue
            log(f"  {m:<12}", end="")
            for tk in test_keys[6:]:
                mu, sd = R[m].get(tk, (0, 0))
                log(f" {mu:>12.1f}±{sd:<4.0f}", end="")
            log()

    # Summary
    avgs = {m: np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]]) for m in R}
    log(f"\n  === SUMMARY (avg over {len(test_keys)} test combos) ===")
    for m in ["Oracle", "CL-r4-0", "CL-r8-0", "Concat-0", "CL-r4", "CL-r8", "LoRA-r4", "Concat+FS", "Full-FT"]:
        if m in avgs:
            pct = avgs[m] / avgs["Oracle"] * 100 if avgs["Oracle"] != 0 else 0
            log(f"    {m:<12} {avgs[m]:>8.1f}  ({pct:>5.1f}% of Oracle)")

    del S_all, A_all, T_all, S_src_t, A_src_t
    torch.cuda.empty_cache()
    return R


def main():
    log("=" * 65)
    log("  Compositional Generalization: 5D Physics Parameters")
    log("=" * 65)
    log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    log(f"[Seed] {SEED}")
    log(f"[Params] {PARAM_NAMES}")
    log(f"[Train] center + single-axis = {len(make_train_thetas())} combos")
    log(f"[Test] multi-axis = {len(make_test_thetas())} combos")
    t0 = time.time()

    results = {}
    for ek, cfg in COMP_CONFIGS.items():
        try:
            results[ek] = run_env(ek, cfg)
        except Exception as e:
            log(f"\n  ERROR {ek}: {e}")
            log(traceback.format_exc())

    elapsed = time.time() - t0
    log(f"\n{'='*65}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*65}")

    # Save
    jout = {}
    for ek, R in results.items():
        jout[ek] = {m: {tk: {"mean": float(v[0]), "std": float(v[1])}
                        for tk, v in tvals.items()}
                    for m, tvals in R.items()}
    with open("results/results_comp5d.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"  Saved results/results_comp5d.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
