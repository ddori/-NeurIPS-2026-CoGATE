#!/usr/bin/env python3
"""
Ablation: Additive gate vs Factored (multiplicative) gate vs Joint gate.
Runs on HalfCheetah-5D. Reuses cached experts.

OPTIMIZED v2: shared base, fewer demos, r4 only (r8 already in results_ablation5d),
CPU fallback safe.
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_ablation_additive.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

from src.models import ContextLoRAPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
N_DEMO = 30  # fewer demos to reduce memory
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

def make_train_thetas():
    thetas = [CENTER[:]]
    for i, pname in enumerate(PARAM_NAMES):
        for v in AXIS_VALUES[pname]:
            if v == CENTER[i]: continue
            t = CENTER[:]; t[i] = v; thetas.append(t)
    return thetas

def make_test_thetas():
    thetas = []
    for i, j in itertools.combinations(range(D_THETA), 2):
        vals_i = [v for v in AXIS_VALUES[PARAM_NAMES[i]] if v != CENTER[i]]
        vals_j = [v for v in AXIS_VALUES[PARAM_NAMES[j]] if v != CENTER[j]]
        t = CENTER[:]; t[i] = vals_i[0]; t[j] = vals_j[-1]; thetas.append(t)
    t = CENTER[:]; t[0]=-6.0; t[1]=1.3; t[2]=0.5; thetas.append(t)
    t = CENTER[:]; t[0]=-14.0; t[3]=2.0; t[4]=0.5; thetas.append(t)
    t = CENTER[:]; t[1]=0.75; t[2]=2.0; t[3]=0.5; thetas.append(t)
    return thetas

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)

def make_env(cfg, theta_vec=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec)))
    return env

def env_dims(cfg):
    env = make_env(cfg); od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    lo, hi = env.action_space.low.copy(), env.action_space.high.copy(); env.close()
    return od, ad, lo, hi

def load_expert(cfg, theta_vec):
    tag = f"{cfg['env_id']}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_1000k"
    return PPO.load(os.path.join("experts", f"{tag}.zip"), device=PPO_DEVICE)

def collect_demos(ppo, cfg, theta_vec, n_ep):
    env = make_env(cfg, theta_vec); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close(); return np.array(ss), np.array(aa)

def eval_fn(fn, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def eval_ppo(ppo, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(DEVICE)
            return model(s, t).squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def ts(tv):
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"


def main():
    cfg = dict(env_id="HalfCheetah-v4")
    log("=" * 60)
    log("  Ablation: Additive vs Factored vs Joint gates (HC-5D)")
    log("  r4 only, 30 demos/config")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()

    # 1. Collect demos (load expert, collect, free immediately)
    log("\n[1] Collecting demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ppo = load_expert(cfg, tv)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        del ppo; gc.collect()

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  Train: {len(S_np)} samples")
    del all_S, all_A, all_T

    # Collect test demos
    fs_data = {}
    for tv in test_thetas:
        ppo = load_expert(cfg, tv)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)
        del ppo; gc.collect()

    # Move to device
    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)
    del S_np, A_np, T_norm; gc.collect()

    # 2. Train base network ONCE
    log("\n[2] Training shared base network (BC, unconditioned)")
    set_seed(SEED)
    base_template = ContextLoRAPolicy(od, ad, rank=4, d_theta=D_THETA, gate_type='factored').to(DEVICE)
    for p in base_template.adapt_params(): p.requires_grad = False
    train_bc(base_template, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    # Save base params
    base_state = {}
    for n, p in base_template.named_parameters():
        if "gate" not in n and "lora" not in n:
            base_state[n] = p.detach().cpu().clone()
    log(f"  Base trained")
    del base_template; torch.cuda.empty_cache(); gc.collect()

    # 3. Train each gate variant (adapt only)
    log("\n[3] Training gate variants (adapt only)")
    RANK = 4
    models = {}
    for gate_type in ['factored', 'additive', 'joint']:
        name = f"{gate_type}-r{RANK}"
        log(f"  {name}...")
        set_seed(SEED)
        m = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type=gate_type).to(DEVICE)
        # Load shared base
        sd = m.state_dict()
        for k, v in base_state.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v.clone().to(DEVICE)
        m.load_state_dict(sd)
        # Train adapt params only
        for p in m.parameters(): p.requires_grad = True
        l = train_context_lora(m, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
        log(f"    loss={l:.6f} adapt={m.n_adapt_params()} gate={m.n_gate_params()}")
        models[name] = m
        torch.cuda.empty_cache(); gc.collect()

    # 4. Evaluate
    log("\n[4] Evaluation")
    R = {}
    for tv in test_thetas:
        tk = ts(tv)

        # Oracle
        ppo = load_expert(cfg, tv)
        R.setdefault("Oracle", {})[tk] = eval_ppo(ppo, cfg, tv)
        del ppo; gc.collect()

        # Gate variants
        for name, model in models.items():
            # Zero-shot
            fn = mk_fn_cond(model, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(f"{name}-0", {})[tk] = eval_fn(fn, cfg, tv)

            # Few-shot
            ss, aa = fs_data[tuple(tv)]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
            fm = calibrate_context_lora(model, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(name, {})[tk] = eval_fn(fn, cfg, tv)
            del fm, Sf, Af, Tf; torch.cuda.empty_cache()

        log(f"  {tk}: " + " ".join(
            f"{gt[:4]}(z={R[f'{gt}-r{RANK}-0'][tk][0]:.0f},f={R[f'{gt}-r{RANK}'][tk][0]:.0f})"
            for gt in ['factored', 'additive', 'joint']))

    # 5. Summary
    oracle_avg = np.mean([R['Oracle'][tk][0] for tk in R['Oracle']])
    log(f"\n{'='*60}")
    log(f"  Gate Ablation Results (HC-5D r={RANK}, oracle_avg={oracle_avg:.0f})")
    log(f"{'='*60}")
    log(f"  {'Method':<20} {'Zero-shot':>10} {'%Orc':>6} {'Few-shot':>10} {'%Orc':>6}")
    log(f"  {'-'*55}")
    for gt in ['factored', 'additive', 'joint']:
        name = f"{gt}-r{RANK}"
        zs = np.mean([R[f"{name}-0"][tk][0] for tk in R[f"{name}-0"]])
        fs = np.mean([R[name][tk][0] for tk in R[name]])
        log(f"  {name:<20} {zs:>10.1f} {zs/oracle_avg*100:>5.1f}% {fs:>10.1f} {fs/oracle_avg*100:>5.1f}%")

    # Save
    jout = {m: {tk: {"mean": float(v[0]), "std": float(v[1])} for tk, v in tv_dict.items()}
            for m, tv_dict in R.items()}
    with open("results/results_ablation_additive.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"\nSaved to results/results_ablation_additive.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
