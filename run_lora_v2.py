#!/usr/bin/env python3
"""
LoRA v2: Improved LoRA methods for RL Policy Transfer.

New methods:
  1. LoRA-multi: base trained on multi-env data (unconditioned) + LoRA adapt
  2. ContextLoRA: context-gated LoRA (ΔW = A·diag(g(θ))·B) for zero-shot + few-shot

Compares against baselines from results_lora.json (LoRA, Concat, HyperNet, TIDE, Oracle).
"""
import os, sys, io, time, json, warnings, copy, traceback, gc
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_lora_v2.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import (TIDEPolicy, ConcatPolicy, PlainPolicy,
                        HyperNetPolicy, LoRAPolicy, ContextLoRAPolicy)
from src.training import (train_bc, train_context_lora, calibrate_lora,
                          calibrate_context_lora, calibrate_tide_fast,
                          fewshot_finetune)
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 2
BC_EPOCHS = 200
FS_EPOCHS = 30
FS_LR = 5e-3

COMP_CONFIGS = {
    "Hopper-GravMass": dict(
        env_id="Hopper-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
    "HalfCheetah-GravMass": dict(
        env_id="HalfCheetah-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
    "Walker2d-GravMass": dict(
        env_id="Walker2d-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-7.0, 0.75], [-7.0, 1.3], [-10.0, 1.0],
                      [-13.0, 0.75], [-13.0, 1.3]],
        test_thetas=[[-7.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-13.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
}

# ============================================================
#  Env helpers (same as run_lora_exp.py)
# ============================================================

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
            o, r, d, tr, _ = env.step(a); ret += r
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

def eval_policy_fn(fn, cfg, theta_vec, n_ep=20, max_steps=1000):
    env = make_comp_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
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
            a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(DEVICE)
            a = model(s, t)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def theta_str(tv):
    return f"({','.join(f'{v:.1f}' for v in tv)})"


# ============================================================
#  Main experiment per environment
# ============================================================

def run_env(ek, cfg, prev_results=None):
    log(f"\n{'='*65}")
    log(f"  {ek}")
    log(f"{'='*65}")
    od, ad, lo, hi = comp_env_dims(cfg)
    log(f"  obs={od} act={ad}")

    all_train = [cfg["src"]] + cfg["train_thetas"]
    all_test = cfg["test_thetas"]
    all_thetas = all_train + all_test

    # === 1. PPO Experts (cached) ===
    log(f"\n  [1] PPO Experts ({len(all_thetas)} combos)")
    experts = {}
    for tv in all_thetas:
        log(f"    {theta_str(tv)}...", end=" ")
        ppo = train_comp_expert(cfg, tv)
        mu, sd = eval_comp_ppo(ppo, cfg, tv, n_ep=20)
        experts[tuple(tv)] = ppo
        log(f"{mu:.1f}+/-{sd:.1f}")

    # === 2. Collect demos ===
    log(f"\n  [2] Collecting demos")
    src_S, src_A = collect_comp_demos(experts[tuple(cfg["src"])], cfg, cfg["src"], n_ep=50)
    S_src = torch.FloatTensor(src_S).to(DEVICE)
    A_src = torch.FloatTensor(src_A).to(DEVICE)
    log(f"    Source: {len(src_S)} samples")

    all_S, all_A, all_T = [src_S], [src_A], [np.tile(cfg["src"], (len(src_S), 1))]
    for tv in cfg["train_thetas"]:
        ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)
    log(f"    Multi-env: {len(S_all)} samples from {len(all_train)} combos")

    # Few-shot demos for test combos
    fs_data = {}
    for tv in all_test:
        ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    # === 3. Train new models ===
    log(f"\n  [3] Training new models")

    # --- LoRA-multi: base on multi-env (unconditioned) ---
    lora_multi = {}
    for rank in [4, 8]:
        log(f"    LoRA-multi-r{rank} (multi-env base)...", end=" ")
        m = LoRAPolicy(od, ad, rank=rank).to(DEVICE)
        for p in m.lora_params(): p.requires_grad = False
        l = train_bc(m, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
        for p in m.lora_params(): p.requires_grad = True
        lora_multi[rank] = m
        log(f"loss={l:.6f} base={m.n_base_params()} lora={m.n_lora_params()}")

    # --- ContextLoRA: base on MULTI-ENV, then train ctx+gates+LoRA on multi-env ---
    ctx_lora = {}
    for rank in [4, 8]:
        log(f"    CtxLoRA-r{rank} (phase1: multi-env base)...", end=" ")
        m = ContextLoRAPolicy(od, ad, rank=rank, d_theta=D_THETA).to(DEVICE)
        # Phase 1: train base on multi-env data (unconditioned, same as LoRA-multi)
        for p in m.adapt_params(): p.requires_grad = False
        l1 = train_bc(m, S_all, A_all, T_all,
                      n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
        for p in m.parameters(): p.requires_grad = True
        log(f"base_loss={l1:.6f}", end=" ")
        # Phase 2: freeze base, train adapt params on multi-env
        log(f"(phase2: ctx+lora)...", end=" ")
        l2 = train_context_lora(m, S_all, A_all, T_all,
                                n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)
        ctx_lora[rank] = m
        log(f"adapt_loss={l2:.6f} base={m.n_base_params()} adapt={m.n_adapt_params()} gate={m.n_gate_params()}")

    # === 4. Evaluate ===
    log(f"\n  [4] Few-shot + Zero-shot Evaluation ({FS_EPOCHS} epochs)")
    R = {}
    test_keys = [tuple(tv) for tv in all_test]

    # Oracle
    for tv in all_test:
        tk = tuple(tv)
        R.setdefault("Oracle", {})[tk] = eval_comp_ppo(experts[tk], cfg, tv, n_ep=20)

    # LoRA-multi zero-shot (base only, no LoRA adapt)
    log(f"    LoRA-multi-0 (zero-shot)...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        fn = mk_fn_uncond(lora_multi[4], lo, hi)
        R.setdefault("LM-0", {})[tk] = eval_policy_fn(fn, cfg, tv)
    log("done")

    # LoRA-multi few-shot
    for rank in [4, 8]:
        mname = f"LM-r{rank}"
        log(f"    {mname} (few-shot)...", end=" ")
        for tv in all_test:
            tk = tuple(tv)
            ss, aa = fs_data[tk]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            fm = calibrate_lora(lora_multi[rank], Sf, Af,
                                n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_uncond(fm, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)
            del fm, Sf, Af
        torch.cuda.empty_cache(); gc.collect()
        log("done")

    # ContextLoRA zero-shot (just input θ, no target data)
    for rank in [4, 8]:
        mname = f"CL-r{rank}-0"
        log(f"    {mname} (zero-shot)...", end=" ")
        for tv in all_test:
            tk = tuple(tv)
            fn = mk_fn_cond(ctx_lora[rank], tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)
        log("done")

    # ContextLoRA few-shot
    for rank in [4, 8]:
        mname = f"CL-r{rank}"
        log(f"    {mname} (few-shot)...", end=" ")
        for tv in all_test:
            tk = tuple(tv)
            ss, aa = fs_data[tk]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
            fm = calibrate_context_lora(ctx_lora[rank], Sf, Af, Tf,
                                        n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)
            del fm, Sf, Af, Tf
        torch.cuda.empty_cache(); gc.collect()
        log("done")

    # Load previous baselines for comparison
    if prev_results and ek in prev_results:
        prev = prev_results[ek]["methods"]
        for mname in ["Concat+FS", "HyperNet+FS", "TIDE-fast", "Full-FT", "LoRA-r4", "LoRA-r8"]:
            if mname in prev:
                for tk_str, val in prev[mname].items():
                    tk = tuple(json.loads(tk_str.replace("(","[").replace(")","]")))
                    R.setdefault(mname, {})[tk] = (val["mean"], val["std"])

    # === 5. Print results ===
    log(f"\n  === RESULTS ({FS_EPOCHS} epochs) ===")
    morder = ["Oracle",
              "LoRA-r4", "LoRA-r8",
              "LM-r4", "LM-r8",
              "CL-r4-0", "CL-r8-0",
              "CL-r4", "CL-r8",
              "Full-FT", "TIDE-fast", "Concat+FS", "HyperNet+FS"]

    log(f"  {'Method':<16} {'Params':>8}", end="")
    for tv in all_test:
        log(f" {theta_str(tv):>12}", end="")
    log(f" {'Avg':>8}")
    log(f"  {'-'*90}")

    param_counts = {
        "Oracle": "-",
        "LoRA-r4": str(LoRAPolicy(od,ad,rank=4).n_lora_params()),
        "LoRA-r8": str(LoRAPolicy(od,ad,rank=8).n_lora_params()),
        "LM-r4": str(lora_multi[4].n_lora_params()),
        "LM-r8": str(lora_multi[8].n_lora_params()),
        "CL-r4-0": str(ctx_lora[4].n_gate_params()) + "*",
        "CL-r8-0": str(ctx_lora[8].n_gate_params()) + "*",
        "CL-r4": str(ctx_lora[4].n_adapt_params()),
        "CL-r8": str(ctx_lora[8].n_adapt_params()),
        "Full-FT": "~137K",
        "TIDE-fast": "~10K",
        "Concat+FS": "~137K",
        "HyperNet+FS": "~170K",
    }

    for m in morder:
        if m not in R: continue
        log(f"  {m:<16} {param_counts.get(m,'?'):>8}", end="")
        for tv in all_test:
            tk = tuple(tv)
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>8.1f}±{sd:<3.0f}", end="")
        avg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        log(f" {avg:>8.1f}")

    # Key comparison
    new_methods = {m: np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
                   for m in R.keys()}
    best_new = max(["LM-r4", "LM-r8", "CL-r4", "CL-r8"],
                   key=lambda m: new_methods.get(m, 0))
    best_old_lora = max(["LoRA-r4", "LoRA-r8"],
                        key=lambda m: new_methods.get(m, 0))

    log(f"\n  KEY COMPARISON:")
    log(f"    Best new:  {best_new}={new_methods.get(best_new,0):.1f}")
    log(f"    Best LoRA: {best_old_lora}={new_methods.get(best_old_lora,0):.1f}")
    for bl in ["Concat+FS", "HyperNet+FS", "Oracle"]:
        if bl in new_methods:
            log(f"    {bl}: {new_methods[bl]:.1f}")

    # Check zero-shot
    for zs in ["CL-r4-0", "CL-r8-0"]:
        if zs in new_methods:
            log(f"    {zs} (zero-shot): {new_methods[zs]:.1f}")

    del S_all, A_all, T_all, S_src, A_src
    torch.cuda.empty_cache()
    return dict(methods=R, tnorm_mean=tnorm_mean.tolist(), tnorm_std=tnorm_std.tolist())


# ============================================================
#  Main
# ============================================================

def main():
    log("=" * 65)
    log("  LoRA v2: LoRA-multi + ContextLoRA")
    log("=" * 65)
    log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    t0 = time.time()

    # Load previous results for baseline comparison
    prev_results = {}
    if os.path.exists("results/results_lora.json"):
        with open("results/results_lora.json") as f:
            prev_results = json.load(f)

    SKIP_ENVS = set(os.environ.get("SKIP_ENVS", "").split(",")) - {""}
    results = {}
    for ek, cfg in COMP_CONFIGS.items():
        if ek in SKIP_ENVS:
            log(f"\n  SKIP {ek} (already done)")
            continue
        try:
            results[ek] = run_env(ek, cfg, prev_results)
        except Exception as e:
            log(f"\n  ERROR {ek}: {e}")
            log(traceback.format_exc())

    elapsed = time.time() - t0
    log(f"\n{'='*65}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*65}")

    # Save
    def _s(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating, np.float64)): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, tuple): return list(v)
        return str(v)
    jout = {}
    for k, v in results.items():
        jout[k] = {
            "methods": {m: {str(tk): {"mean": float(d[0]), "std": float(d[1])}
                           for tk, d in res.items()}
                       for m, res in v["methods"].items()},
        }
    with open("results/results_lora_v2.json", "w") as f:
        json.dump(jout, f, indent=2, default=_s)
    log(f"  Saved results/results_lora_v2.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
