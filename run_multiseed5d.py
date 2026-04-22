#!/usr/bin/env python3
"""
Multi-seed validation for 5D compositional experiments.
Runs seeds 1 and 2 (seed 42 already done) for CoGATE-r8 and Concat only.
Focus: zero-shot comparison (the main claim).
"""
import os, sys, io, time, json, warnings, copy, gc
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

LOG = open("run_log_multiseed5d.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import ContextLoRAPolicy, ConcatPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora, fewshot_finetune
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5; BC_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3
SEEDS = [1, 2]  # seed 42 already done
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

def train_expert(cfg, theta_vec):
    tag = f"{cfg['env_id']}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    if os.path.exists(path): return PPO.load(path, device=PPO_DEVICE)
    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec))); return e
    venv = make_vec_env(_mk, n_envs=8)
    model = PPO("MlpPolicy", venv, verbose=0, device=PPO_DEVICE,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=cfg["ppo_steps"]); model.save(path); venv.close()
    return model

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

COMP_CONFIGS = {
    "HalfCheetah-5D": dict(env_id="HalfCheetah-v4", ppo_steps=1_000_000),
    "Hopper-5D": dict(env_id="Hopper-v4", ppo_steps=1_000_000),
    "Walker2d-5D": dict(env_id="Walker2d-v4", ppo_steps=1_000_000),
}

def run_seed_env(ek, cfg, seed):
    log(f"\n  [{ek} seed={seed}]")
    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    all_thetas = train_thetas + test_thetas

    # Experts (cached, seed-independent)
    experts = {tuple(tv): train_expert(cfg, tv) for tv in all_thetas}

    # Demos (seed-independent — deterministic policy)
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)

    fs_data = {}
    for tv in test_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    # Train with this seed
    set_seed(seed)

    # CL-r8
    log(f"    CL-r8...", end=" ")
    cl8 = ContextLoRAPolicy(od, ad, rank=8, d_theta=D_THETA).to(DEVICE)
    for p in cl8.adapt_params(): p.requires_grad = False
    train_bc(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cl8.parameters(): p.requires_grad = True
    train_context_lora(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)
    log("done")

    # Concat
    log(f"    Concat...", end=" ")
    concat_m = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    train_bc(concat_m, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log("done")

    # Evaluate
    R = {}
    for tv in test_thetas:
        tk = ts(tv)
        R.setdefault("Oracle", {})[tk] = eval_ppo(experts[tuple(tv)], cfg, tv)

        fn = mk_fn_cond(cl8, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("CL-r8-0", {})[tk] = eval_fn(fn, cfg, tv)

        fn = mk_fn_cond(concat_m, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("Concat-0", {})[tk] = eval_fn(fn, cfg, tv)

        # Few-shot CL-r8
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        fm = calibrate_context_lora(cl8, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("CL-r8", {})[tk] = eval_fn(fn, cfg, tv)
        del fm

        # Few-shot Concat
        fm = fewshot_finetune(concat_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=True, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("Concat+FS", {})[tk] = eval_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf

    avgs = {m: np.mean([R[m][tk][0] for tk in R[m]]) for m in R}
    oracle_avg = avgs["Oracle"]
    for m in ["CL-r8-0", "Concat-0", "CL-r8", "Concat+FS"]:
        log(f"    {m}: {avgs[m]:.1f} ({avgs[m]/oracle_avg*100:.1f}%)")

    del S_all, A_all, T_all; torch.cuda.empty_cache(); gc.collect()
    return R

def main():
    log("Multi-seed 5D validation")
    log(f"Seeds: {SEEDS}, Device: {DEVICE}")

    all_results = {}
    for seed in SEEDS:
        log(f"\n{'='*60}\n  SEED {seed}\n{'='*60}")
        for ek, cfg in COMP_CONFIGS.items():
            try:
                key = f"{ek}_s{seed}"
                all_results[key] = run_seed_env(ek, cfg, seed)
            except Exception as e:
                log(f"ERROR {ek} seed={seed}: {e}")
                import traceback; log(traceback.format_exc())

    # Summary across seeds
    log(f"\n{'='*60}\n  MULTI-SEED SUMMARY\n{'='*60}")

    # Load seed 42 results
    with open("results/results_comp5d.json") as f:
        s42 = json.load(f)

    for ek in COMP_CONFIGS:
        log(f"\n  {ek}:")
        for method in ["CL-r8-0", "Concat-0", "CL-r8", "Concat+FS"]:
            vals = []
            # Seed 42
            if ek in s42 and method in s42[ek]:
                avg42 = np.mean([s42[ek][method][tk]["mean"] for tk in s42[ek][method]])
                orc42 = np.mean([s42[ek]["Oracle"][tk]["mean"] for tk in s42[ek]["Oracle"]])
                vals.append(avg42 / orc42 * 100)
            # Other seeds
            for seed in SEEDS:
                key = f"{ek}_s{seed}"
                if key in all_results and method in all_results[key]:
                    R = all_results[key]
                    avg = np.mean([R[method][tk][0] for tk in R[method]])
                    orc = np.mean([R["Oracle"][tk][0] for tk in R["Oracle"]])
                    vals.append(avg / orc * 100)
            if vals:
                log(f"    {method:<12} seeds=[{', '.join(f'{v:.1f}' for v in vals)}] mean={np.mean(vals):.1f}±{np.std(vals):.1f}")

    # Save
    jout = {}
    for key, R in all_results.items():
        jout[key] = {m: {tk: {"mean": float(v[0]), "std": float(v[1])}
                         for tk, v in tvals.items()}
                     for m, tvals in R.items()}
    with open("results/results_multiseed5d.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"\nSaved results/results_multiseed5d.json")

if __name__ == "__main__":
    try: main()
    except Exception as e:
        log(f"FATAL: {e}"); import traceback; log(traceback.format_exc())
    finally: LOG.close()
