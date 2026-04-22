#!/usr/bin/env python3
"""
Fill missing Ant-2M baselines: LoRA-r4, Full-FT, FiLM/TIDE.
Reuses cached PPO experts from run_ant2m.py (2M steps).
"""
import os, sys, io, json, warnings, copy, gc
import itertools
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_ant2m_extra.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

from src.models import ContextLoRAPolicy, ConcatPolicy, PlainPolicy, LoRAPolicy
from src.training import (train_bc, train_context_lora, calibrate_context_lora,
                          calibrate_lora, fewshot_finetune)
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5; BC_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
PPO_STEPS = 2_000_000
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
    tag = f"{cfg['env_id']}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{PPO_STEPS//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    return PPO.load(path, device=PPO_DEVICE)

def collect_demos(ppo, cfg, theta_vec, n_ep=50):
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
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"

def main():
    cfg = dict(env_id="Ant-v4")
    log("="*60)
    log("  Ant-v4 5D — Extra baselines (LoRA, Full-FT, TIDE)")
    log("="*60)
    log(f"[Device] {DEVICE}")

    od, ad, lo, hi = env_dims(cfg)
    log(f"  obs={od} act={ad}")

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    all_thetas = train_thetas + test_thetas

    # 1. Load cached experts
    log(f"\n[1] Loading cached PPO experts")
    experts = {}
    for tv in all_thetas:
        experts[tuple(tv)] = load_expert(cfg, tv)
    log(f"  Loaded {len(experts)} experts")

    # 2. Collect demos
    log(f"\n[2] Collecting demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        if tv == CENTER: S_src, A_src = ss, aa

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)
    S_src_t = torch.FloatTensor(S_src).to(DEVICE)
    A_src_t = torch.FloatTensor(A_src).to(DEVICE)
    log(f"  Train: {len(S_all)} samples")

    fs_data = {}
    for tv in test_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    # 3. Train missing models
    log(f"\n[3] Training models")
    set_seed(SEED)

    # LoRA-r4
    log(f"  LoRA-r4...", end=" ")
    lora4 = LoRAPolicy(od, ad, rank=4).to(DEVICE)
    for p in lora4.lora_params(): p.requires_grad = False
    l = train_bc(lora4, S_src_t, A_src_t, torch.zeros(len(S_src_t),1,device=DEVICE),
                 n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in lora4.lora_params(): p.requires_grad = True
    log(f"loss={l:.6f}")

    # Plain (for Full-FT)
    log(f"  Plain...", end=" ")
    plain_m = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(plain_m, S_src_t, A_src_t, torch.zeros(len(S_src_t),1,device=DEVICE),
                 n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    # TIDE — try to import, may not exist for Ant
    try:
        from src.models import TIDEPolicy
        log(f"  TIDE...", end=" ")
        tide = TIDEPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
        # Phase 1: body (env params frozen, but TIDE always needs t)
        for p in tide.env_params(): p.requires_grad = False
        train_bc(tide, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
        # Phase 2: env
        for p in tide.parameters(): p.requires_grad = False
        for p in tide.env_params(): p.requires_grad = True
        train_bc(tide, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
        # Phase 3: joint
        for p in tide.parameters(): p.requires_grad = True
        l = train_bc(tide, S_all, A_all, T_all, n_epochs=100, cond=True, device=DEVICE)
        log(f"loss={l:.6f}")
        has_tide = True
    except Exception as e:
        log(f"  TIDE skipped: {e}")
        has_tide = False

    # 4. Evaluate
    log(f"\n[4] Evaluation")

    # Load existing results
    with open("results/results_ant2m.json") as f:
        R_existing = json.load(f)

    R = {}
    for tv in test_thetas:
        tk = ts(tv)
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        # LoRA-r4
        fm = calibrate_lora(lora4, Sf, Af, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        R.setdefault("LoRA-r4", {})[tk] = eval_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        # Full-FT
        fm = fewshot_finetune(plain_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=False, device=DEVICE)
        R.setdefault("Full-FT", {})[tk] = eval_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        # TIDE
        if has_tide:
            fn = mk_fn_cond(tide, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault("TIDE-0", {})[tk] = eval_fn(fn, cfg, tv)
            fm = fewshot_finetune(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=True, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault("TIDE", {})[tk] = eval_fn(fn, cfg, tv)
            del fm

        del Sf, Af, Tf
        log(f"  {tk}: LoRA={R['LoRA-r4'][tk][0]:.0f} FT={R['Full-FT'][tk][0]:.0f}" +
            (f" TIDE-0={R['TIDE-0'][tk][0]:.0f} TIDE={R['TIDE'][tk][0]:.0f}" if has_tide else ""))

    # Summary
    oracle_avg = np.mean([R_existing['Oracle'][k]['mean'] for k in R_existing['Oracle']])
    log(f"\n{'='*60}")
    log(f"  Ant-5D Extra Baselines")
    log(f"{'='*60}")
    for m in R:
        avg = np.mean([R[m][tk][0] for tk in R[m]])
        log(f"  {m:<12} avg={avg:.1f} ({avg/oracle_avg*100:.1f}%)")

    # Merge into existing results
    for m in R:
        R_existing[m] = {tk: {"mean": float(v[0]), "std": float(v[1])}
                         for tk, v in R[m].items()}
    with open("results/results_ant2m.json", "w") as f:
        json.dump(R_existing, f, indent=2)
    log(f"\nMerged into results/results_ant2m.json")

if __name__ == "__main__":
    try: main()
    except Exception as e:
        log(f"FATAL: {e}"); import traceback; log(traceback.format_exc())
    finally: LOG.close()
