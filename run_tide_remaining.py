#!/usr/bin/env python3
"""
Run TIDE/FiLM baseline on Hopper-5D and Walker2d-5D.
Fills the "---" entries in the paper's Tables 2 and 3.
Reuses cached experts.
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

LOG = open("run_log_tide_remaining.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import TIDEPolicy
from src.training import train_tide_twophase, calibrate_tide_fast
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5
FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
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

CONFIGS = {
    "Hopper-5D": dict(env_id="Hopper-v4", ppo_steps=1_000_000),
    "Walker2d-5D": dict(env_id="Walker2d-v4", ppo_steps=1_000_000),
}

def run_env(ek, cfg):
    log(f"\n{'='*60}\n  {ek}\n{'='*60}")
    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    all_thetas = train_thetas + test_thetas

    log(f"  Loading experts...")
    experts = {}
    for tv in all_thetas:
        experts[tuple(tv)] = train_expert(cfg, tv)
    log(f"  {len(experts)} experts")

    log(f"  Collecting demos...")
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
    T_src = torch.FloatTensor(np.tile(
        (np.array(CENTER) - tnorm_mean) / tnorm_std, (len(S_src), 1)
    )).to(DEVICE)

    fs_data = {}
    for tv in test_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    set_seed(SEED)

    # Train TIDE
    log(f"  Training TIDE (d_theta=5)...", end=" ")
    tide = TIDEPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_tide_twophase(tide, S_src_t, A_src_t, T_src,
                            S_all, A_all, T_all,
                            ep_body=150, ep_env=150, ep_joint=80, device=DEVICE)
    log(f"loss={l:.6f}")

    # Evaluate
    R = {}
    for tv in test_thetas:
        tk = ts(tv)
        R.setdefault("Oracle", {})[tk] = eval_ppo(experts[tuple(tv)], cfg, tv)

        fn = mk_fn_cond(tide, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-0", {})[tk] = eval_fn(fn, cfg, tv)

        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        fm = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE", {})[tk] = eval_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf

        log(f"    {tk}: Orc={R['Oracle'][tk][0]:.0f} TIDE-0={R['TIDE-0'][tk][0]:.0f} TIDE={R['TIDE'][tk][0]:.0f}")

    avgs = {m: np.mean([R[m][tk][0] for tk in R[m]]) for m in R}
    oracle_avg = avgs["Oracle"]
    log(f"\n  {ek} Summary:")
    for m in ["Oracle", "TIDE-0", "TIDE"]:
        pct = avgs[m] / oracle_avg * 100
        log(f"    {m:<12} {avgs[m]:>8.1f} ({pct:.1f}%)")

    torch.cuda.empty_cache(); gc.collect()
    return R

def main():
    log("TIDE baseline: Hopper + Walker2d (5D)")
    results = {}
    for ek, cfg in CONFIGS.items():
        try:
            results[ek] = run_env(ek, cfg)
        except Exception as e:
            log(f"ERROR {ek}: {e}")
            import traceback; log(traceback.format_exc())

    jout = {}
    for ek, R in results.items():
        jout[ek] = {m: {tk: {"mean": float(v[0]), "std": float(v[1])}
                        for tk, v in tvals.items()}
                    for m, tvals in R.items()}
    with open("results/results_tide_remaining.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"Saved results/results_tide_remaining.json")

if __name__ == "__main__":
    try: main()
    except Exception as e:
        log(f"FATAL: {e}"); import traceback; log(traceback.format_exc())
    finally: LOG.close()
