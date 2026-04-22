#!/usr/bin/env python3
"""
Compositional Generalization Experiment for TIDE.

Core hypothesis: When MULTIPLE physics parameters change simultaneously,
TIDE's FiLM-based multiplicative conditioning enables compositional
generalization that simple concatenation-based methods cannot achieve.

Key idea: Train on a SUBSET of (param1, param2) combinations.
Test on HELD-OUT combinations where each individual value was seen
during training, but the specific combination was not.

FiLM advantage: Each affine modulation layer can independently handle
different parameter effects (e.g., layer 1 for gravity, layer 2 for mass),
enabling factored representation that composes naturally.
"""
import os, sys, io, time, json, warnings, copy, traceback
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_compositional.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import TIDEPolicy, ConcatPolicy, PlainPolicy, HyperNetPolicy
from src.training import (train_bc, train_tide_twophase, calibrate_env_module,
                          calibrate_tide_fast, fewshot_finetune)
from src.envs import set_multi_physics, _orig_body_cache

import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

# Use SAC for MuJoCo (better sample efficiency), PPO for classic
USE_SAC_MUJOCO = bool(os.environ.get("USE_SAC", ""))

# ============================================================
#  Compositional Environment Configs
# ============================================================
# Design: 3x3 grid, train on 5 combos (X-pattern), test on 4 held-out combos.
# Each individual param value appears in training, but specific combos are new.

_FAST = not bool(os.environ.get("FULL_PPO", ""))

COMP_CONFIGS = {
    "Hopper-GravMass": dict(
        env_id="Hopper-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[
            [-6.0, 0.75], [-6.0, 1.3],
            [-10.0, 1.0],
            [-14.0, 0.75], [-14.0, 1.3],
        ],
        test_thetas=[
            [-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0],
        ],
        ppo_steps=1_000_000,
        n_envs=8, min_good_return=200,
        desc="Hopper gravity+mass (Compositional)",
    ),
    "HalfCheetah-GravMass": dict(
        env_id="HalfCheetah-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[
            [-6.0, 0.75], [-6.0, 1.3],
            [-10.0, 1.0],
            [-14.0, 0.75], [-14.0, 1.3],
        ],
        test_thetas=[
            [-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0],
        ],
        ppo_steps=1_000_000,
        n_envs=8, min_good_return=200,
        desc="HalfCheetah gravity+mass (Compositional)",
    ),
    "Walker2d-GravMass": dict(
        env_id="Walker2d-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[
            [-7.0, 0.75], [-7.0, 1.3],
            [-10.0, 1.0],
            [-13.0, 0.75], [-13.0, 1.3],
        ],
        test_thetas=[
            [-7.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-13.0, 1.0],
        ],
        ppo_steps=1_000_000,
        n_envs=8, min_good_return=200,
        desc="Walker2d gravity+mass (Compositional)",
    ),
    "Pendulum-GravLen": dict(
        env_id="Pendulum-v1", cat="classic",
        param_names=["gravity", "length"],
        src=[9.81, 1.0],
        train_thetas=[
            [5.0, 0.5], [5.0, 1.5],
            [10.0, 1.0],
            [15.0, 0.5], [15.0, 1.5],
        ],
        test_thetas=[
            [5.0, 1.0], [10.0, 0.5], [10.0, 1.5], [15.0, 1.0],
        ],
        ppo_steps=500_000,
        n_envs=8, min_good_return=-500,
        desc="Pendulum gravity+length (Compositional)",
    ),
}

D_THETA = 2  # All compositional envs have 2D theta


# ============================================================
#  Helper functions
# ============================================================

def make_comp_env(cfg, theta_vec=None):
    """Create env with multiple physics params set."""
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
    """Train expert for a specific (param1, param2) combo.
    Uses SAC for MuJoCo (better sample efficiency), PPO for classic."""
    use_sac = USE_SAC_MUJOCO and cfg["cat"] == "mujoco"
    algo_tag = "sac" if use_sac else "ppo"
    tag = f"{cfg['env_id']}_comp_{algo_tag}_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join(experts_dir, f"{tag}.zip")
    if os.path.exists(path):
        cls = SAC if use_sac else PPO
        return cls.load(path, device=PPO_DEVICE)

    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(cfg["param_names"], theta_vec)))
        return e

    if use_sac:
        env = _mk()
        model = SAC("MlpPolicy", env, verbose=0, device=PPO_DEVICE,
                    learning_rate=3e-4, batch_size=256, gamma=0.99,
                    buffer_size=300_000, learning_starts=10000,
                    tau=0.005, ent_coef="auto")
        model.learn(total_timesteps=cfg["ppo_steps"])
        model.save(path)
        env.close()
    elif cfg["cat"] == "classic":
        venv = make_vec_env(_mk, n_envs=cfg.get("n_envs", 8))
        model = PPO("MlpPolicy", venv, verbose=0, device=PPO_DEVICE,
                    learning_rate=1e-3, n_steps=1024, batch_size=64,
                    n_epochs=10, gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0)
        model.learn(total_timesteps=cfg["ppo_steps"])
        model.save(path)
        venv.close()
    else:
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
    """Create policy function for 2D theta."""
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


def theta_str(tv):
    return f"({','.join(f'{v:.1f}' for v in tv)})"


# ============================================================
#  Main experiment per environment
# ============================================================

def run_comp_env(ek, cfg):
    log(f"\n{'='*65}")
    log(f"  {ek}: {cfg['desc']}")
    log(f"{'='*65}")
    od, ad, lo, hi = comp_env_dims(cfg)
    log(f"  obs={od} act={ad} d_theta={D_THETA}")

    all_train = [cfg["src"]] + cfg["train_thetas"]
    all_test = cfg["test_thetas"]
    all_thetas = all_train + all_test

    # === Phase 1: PPO Experts ===
    log(f"\n  [1] PPO Experts ({len(all_thetas)} combos)")
    experts = {}
    expert_perf = {}
    for tv in all_thetas:
        tk = tuple(tv)
        log(f"    {theta_str(tv)}...", end=" ")
        ppo = train_comp_expert(cfg, tv)
        mu, sd = eval_comp_ppo(ppo, cfg, tv, n_ep=20)
        experts[tk] = ppo
        expert_perf[tk] = (mu, sd)
        ok = "OK" if mu > cfg["min_good_return"] else "WEAK"
        log(f"{mu:.1f}+/-{sd:.1f} [{ok}]")

    # === Phase 2: Collect demos & prepare data ===
    log(f"\n  [2] Collecting demos & training")
    all_S, all_A, all_T = [], [], []
    for tv in all_train:
        tk = tuple(tv)
        ss, aa = collect_comp_demos(experts[tk], cfg, tv, n_ep=50)
        all_S.append(ss)
        all_A.append(aa)
        # 2D theta vector for each sample
        all_T.append(np.tile(tv, (len(ss), 1)))
    log(f"    Demos: {sum(len(s) for s in all_S)} samples from {len(all_train)} combos")

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)  # shape: [N, 2]

    # Normalize each theta dimension independently
    tnorm_mean = T_raw.mean(axis=0)  # [2]
    tnorm_std = T_raw.std(axis=0) + 1e-8  # [2]
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)

    # Source data
    S_src = torch.FloatTensor(all_S[0]).to(DEVICE)
    A_src = torch.FloatTensor(all_A[0]).to(DEVICE)
    src_tn = [(cfg["src"][i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
    T_src = torch.FloatTensor(np.tile(src_tn, (len(all_S[0]), 1))).to(DEVICE)

    EP = 200

    # Train models
    log(f"    Plain...", end=" ")
    plain = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(plain, S_src, A_src, T_src, n_epochs=EP, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    DomainRand...", end=" ")
    dr = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(dr, S_all, A_all, T_all, n_epochs=EP, cond=False, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    Concat (2D theta)...", end=" ")
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=EP, cond=True, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    HyperNet (2D theta)...", end=" ")
    hyper = HyperNetPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(hyper, S_all, A_all, T_all, n_epochs=EP, cond=True, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    TIDE (2D theta, 2-phase)...", end=" ")
    tide = TIDEPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                            ep_body=120, ep_env=120, ep_joint=60,
                            bs=512, lr=1e-3, device=DEVICE)
    log(f"loss={l:.6f}")

    log(f"    TIDE-Factored (2D theta, 2-phase)...", end=" ")
    tide_f = TIDEPolicy(od, ad, d_theta=D_THETA, factored=True).to(DEVICE)
    l = train_tide_twophase(tide_f, S_src, A_src, T_src, S_all, A_all, T_all,
                            ep_body=120, ep_env=120, ep_joint=60,
                            bs=512, lr=1e-3, device=DEVICE)
    log(f"loss={l:.6f}")

    n_tide_fast = tide.n_fast_adapt()
    n_tide_total = sum(p.numel() for p in tide.parameters())
    n_tidef_fast = tide_f.n_fast_adapt()
    n_tidef_total = sum(p.numel() for p in tide_f.parameters())
    n_concat_total = sum(p.numel() for p in concat.parameters())
    log(f"    TIDE fast-adapt: {n_tide_fast} params ({100*n_tide_fast/n_tide_total:.1f}%)")
    log(f"    TIDE-F fast-adapt: {n_tidef_fast} params ({100*n_tidef_fast/n_tidef_total:.1f}%)")
    log(f"    Concat total: {n_concat_total} params")

    # === Phase 3: Zero-shot on test combos ===
    log(f"\n  [3] Zero-shot Evaluation (test combos)")
    eval_thetas = [cfg["src"]] + cfg["test_thetas"]
    R = {}

    for tv in eval_thetas:
        tk = tuple(tv)
        R.setdefault("Oracle", {})[tk] = eval_comp_ppo(experts[tk], cfg, tv, n_ep=20)

    ppo_src = experts[tuple(cfg["src"])]
    for tv in eval_thetas:
        tk = tuple(tv)
        R.setdefault("ZeroShot", {})[tk] = eval_comp_ppo(ppo_src, cfg, tv, n_ep=20)

    for mname, model, method_key in [
        ("Plain", plain, "Plain"),
        ("DomainRand", dr, "Plain"),
        ("Concat-0", concat, "Concat"),
        ("HyperNet-0", hyper, "HyperNet"),
        ("TIDE-0", tide, "TIDE"),
        ("TIDE-F-0", tide_f, "TIDE"),
    ]:
        for tv in eval_thetas:
            tk = tuple(tv)
            fn = mk_fn(model, method_key, tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)

    # === Phase 4: Few-shot calibration on HELD-OUT combos ===
    FS_EPOCHS = 30
    TIDE_FAST_LR = 5e-3
    FS_EPISODES = 20
    log(f"\n  [4] Few-shot Calibration ({FS_EPISODES} ep, {FS_EPOCHS} epochs)")

    # Collect few-shot data
    fs_data = {}
    for tv in eval_thetas:
        tk = tuple(tv)
        ss, aa = collect_comp_demos(experts[tk], cfg, tv, n_ep=FS_EPISODES)
        fs_data[tk] = (ss, aa)

    # TIDE fast calibration (joint ctx)
    log(f"    TIDE-fast...", end=" ")
    for tv in eval_thetas:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=TIDE_FAST_LR, device=DEVICE)
        fn = mk_fn(fm, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-fast", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # TIDE-Factored fast calibration
    log(f"    TIDE-F-fast...", end=" ")
    for tv in eval_thetas:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = calibrate_tide_fast(tide_f, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=TIDE_FAST_LR, device=DEVICE)
        fn = mk_fn(fm, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-F-fast", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # TIDE full env module calibration
    log(f"    TIDE-full...", end=" ")
    for tv in eval_thetas:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = calibrate_env_module(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr_env=1e-3, lr_body=1e-5, device=DEVICE)
        fn = mk_fn(fm, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-full", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # TIDE-Factored full env module calibration
    log(f"    TIDE-F-full...", end=" ")
    for tv in eval_thetas:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = calibrate_env_module(tide_f, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr_env=1e-3, lr_body=1e-5, device=DEVICE)
        fn = mk_fn(fm, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-F-full", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # Baseline few-shot
    for mname, model, cond in [
        ("Concat+FS", concat, True),
        ("HyperNet+FS", hyper, True),
        ("DomainRand+FS", dr, False),
        ("Plain+FS", plain, False),
    ]:
        log(f"    {mname}...", end=" ")
        for tv in eval_thetas:
            tk = tuple(tv)
            ss, aa = fs_data[tk]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
            fm = fewshot_finetune(model, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr=1e-3, cond=cond, device=DEVICE)
            fn = mk_fn(fm, mname.split("+")[0], tv, tnorm_mean, tnorm_std, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)
            del fm, Sf, Af, Tf
        torch.cuda.empty_cache()
        log("done")

    # === Phase 5: Data efficiency on test combos ===
    log(f"\n  [5] Data Efficiency (episodes: 1,3,5,10,20)")
    eff_eps = [1, 3, 5, 10, 20]
    data_eff = {}

    for n_fs in eff_eps:
        log(f"    n={n_fs}...", end=" ")
        tidef_scores, tide_scores, concat_scores, hyper_scores = [], [], [], []
        for tv in cfg["test_thetas"]:
            tk = tuple(tv)
            ss, aa = collect_comp_demos(experts[tk], cfg, tv, n_ep=n_fs)
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

            fm_tf = calibrate_tide_fast(tide_f, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                        lr=TIDE_FAST_LR, device=DEVICE)
            fn_tf = mk_fn(fm_tf, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
            mu_tf, _ = eval_policy_fn(fn_tf, cfg, tv)
            tidef_scores.append(mu_tf)

            fm_t = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                       lr=TIDE_FAST_LR, device=DEVICE)
            fn_t = mk_fn(fm_t, "TIDE", tv, tnorm_mean, tnorm_std, lo, hi)
            mu_t, _ = eval_policy_fn(fn_t, cfg, tv)
            tide_scores.append(mu_t)

            fm_c = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                    lr=1e-3, cond=True, device=DEVICE)
            fn_c = mk_fn(fm_c, "Concat", tv, tnorm_mean, tnorm_std, lo, hi)
            mu_c, _ = eval_policy_fn(fn_c, cfg, tv)
            concat_scores.append(mu_c)

            fm_h = fewshot_finetune(hyper, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                    lr=1e-3, cond=True, device=DEVICE)
            fn_h = mk_fn(fm_h, "HyperNet", tv, tnorm_mean, tnorm_std, lo, hi)
            mu_h, _ = eval_policy_fn(fn_h, cfg, tv)
            hyper_scores.append(mu_h)

            del fm_tf, fm_t, fm_c, fm_h, Sf, Af, Tf
        torch.cuda.empty_cache()

        data_eff[n_fs] = {
            "TIDE-F-fast": float(np.mean(tidef_scores)),
            "TIDE-fast": float(np.mean(tide_scores)),
            "Concat+FS": float(np.mean(concat_scores)),
            "HyperNet+FS": float(np.mean(hyper_scores)),
        }
        tf, t, c, h = np.mean(tidef_scores), np.mean(tide_scores), np.mean(concat_scores), np.mean(hyper_scores)
        log(f"TIDE-F={tf:.1f} TIDE={t:.1f} Concat={c:.1f} Hyper={h:.1f} gap={tf-c:+.1f}")

    # === Print results ===
    test_keys = [tuple(tv) for tv in cfg["test_thetas"]]

    # Zero-shot table
    log(f"\n  === ZERO-SHOT (Compositional) ===")
    morder_zs = ["Oracle", "ZeroShot", "Plain", "DomainRand", "Concat-0", "HyperNet-0", "TIDE-0", "TIDE-F-0"]
    log(f"  {'Method':<16}", end="")
    for tv in eval_thetas:
        log(f" {theta_str(tv):>14}", end="")
    log(f" {'Avg-Test':>10}")
    log(f"  {'-'*100}")
    for m in morder_zs:
        if m not in R: continue
        log(f"  {m:<16}", end="")
        for tv in eval_thetas:
            tk = tuple(tv)
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>10.1f}+/-{sd:<2.0f}", end="")
        tavg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        log(f" {tavg:>10.1f}")

    # Few-shot table
    log(f"\n  === FEW-SHOT ({FS_EPISODES} ep, {FS_EPOCHS} epochs, FAIR) ===")
    morder_fs = ["Oracle", "TIDE-F-fast", "TIDE-F-full", "TIDE-fast", "TIDE-full", "Concat+FS", "HyperNet+FS", "DomainRand+FS", "Plain+FS"]
    log(f"  {'Method':<16}", end="")
    for tv in eval_thetas:
        log(f" {theta_str(tv):>14}", end="")
    log(f" {'Avg-Test':>10}")
    log(f"  {'-'*100}")
    for m in morder_fs:
        if m not in R: continue
        log(f"  {m:<16}", end="")
        for tv in eval_thetas:
            tk = tuple(tv)
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>10.1f}+/-{sd:<2.0f}", end="")
        tavg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        star = " <--" if m == "TIDE-fast" else ""
        log(f" {tavg:>10.1f}{star}")

    # Data efficiency table
    log(f"\n  === DATA EFFICIENCY (Avg over test combos) ===")
    log(f"  {'Eps':<6} {'TIDE-F':>8} {'TIDE':>8} {'Concat':>8} {'Hyper':>8} {'TF-C gap':>9}")
    log(f"  {'-'*50}")
    for n_fs in eff_eps:
        tf = data_eff[n_fs]["TIDE-F-fast"]
        t = data_eff[n_fs]["TIDE-fast"]
        c = data_eff[n_fs]["Concat+FS"]
        h = data_eff[n_fs]["HyperNet+FS"]
        log(f"  {n_fs:<6} {tf:>8.1f} {t:>8.1f} {c:>8.1f} {h:>8.1f} {tf-c:>+9.1f}")

    # Key verdict
    tidef_avg = np.mean([R["TIDE-F-fast"][tk][0] for tk in test_keys if tk in R.get("TIDE-F-fast", {})])
    tidef_full_avg = np.mean([R["TIDE-F-full"][tk][0] for tk in test_keys if tk in R.get("TIDE-F-full", {})])
    tide_avg = np.mean([R["TIDE-fast"][tk][0] for tk in test_keys])
    tide_full_avg = np.mean([R["TIDE-full"][tk][0] for tk in test_keys])
    concat_avg = np.mean([R["Concat+FS"][tk][0] for tk in test_keys])
    hyper_avg = np.mean([R["HyperNet+FS"][tk][0] for tk in test_keys])
    orc_avg = np.mean([R["Oracle"][tk][0] for tk in test_keys])

    # Zero-shot comparison
    tidef_zs = np.mean([R["TIDE-F-0"][tk][0] for tk in test_keys if tk in R.get("TIDE-F-0", {})])
    tide_zs = np.mean([R["TIDE-0"][tk][0] for tk in test_keys if tk in R.get("TIDE-0", {})])
    concat_zs = np.mean([R["Concat-0"][tk][0] for tk in test_keys if tk in R.get("Concat-0", {})])

    log(f"\n  KEY ZERO-SHOT: TIDE-F-0={tidef_zs:.1f} TIDE-0={tide_zs:.1f} Concat-0={concat_zs:.1f}")
    log(f"  KEY FEW-SHOT:  TIDE-F-fast={tidef_avg:.1f} TIDE-fast={tide_avg:.1f} Concat+FS={concat_avg:.1f} HyperNet+FS={hyper_avg:.1f} Oracle={orc_avg:.1f}")
    if tidef_avg > concat_avg and tidef_avg > hyper_avg:
        log(f"  >>> PASS: TIDE-Factored wins compositional generalization! ({n_tidef_fast} params)")
    elif tidef_zs > concat_zs:
        log(f"  >>> PARTIAL: TIDE-F zero-shot improved but few-shot not winning")
    elif tide_avg > concat_avg:
        log(f"  >>> PARTIAL: TIDE-joint wins but factored does not help")
    else:
        log(f"  >>> FAIL: TIDE does not win compositional generalization")

    # Cleanup
    del S_all, A_all, T_all, S_src, A_src, T_src
    torch.cuda.empty_cache()

    return dict(methods=R, expert_perf=expert_perf,
                tnorm_mean=tnorm_mean.tolist(), tnorm_std=tnorm_std.tolist(),
                data_eff=data_eff)


# ============================================================
#  Main
# ============================================================

def main():
    log("=" * 65)
    log("  TIDE Compositional Generalization Experiment")
    log("  Hypothesis: FiLM's multiplicative conditioning enables")
    log("  compositional generalization across multi-parameter changes")
    log("=" * 65)
    log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    log(f"[Mode] {'FAST (500K PPO)' if _FAST else 'FULL PPO'}")
    t0 = time.time()

    results = {}
    for ek, cfg in COMP_CONFIGS.items():
        if cfg["cat"] != "mujoco":
            log(f"\n  Skipping {ek} (MuJoCo only)")
            continue
        try:
            results[ek] = run_comp_env(ek, cfg)
        except Exception as e:
            log(f"\n  ERROR {ek}: {e}")
            log(traceback.format_exc())
            with open("experiment_failures.md", "a", encoding="utf-8") as ff:
                ff.write(f"\n---\n\n## [COMP] {ek} at {time.strftime('%Y-%m-%d %H:%M')}\n\n")
                ff.write(f"```\n{traceback.format_exc()}\n```\n")

    elapsed = time.time() - t0
    log(f"\n{'='*65}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*65}")

    # Summary
    log(f"\n  === COMPOSITIONAL GENERALIZATION SUMMARY ===")
    n_pass = 0
    for ek, res in results.items():
        R = res["methods"]
        test_keys = [tuple(tv) for tv in COMP_CONFIGS[ek]["test_thetas"]]
        tidef_v = np.mean([R["TIDE-F-fast"][tk][0] for tk in test_keys if tk in R.get("TIDE-F-fast", {})])
        tide_v = np.mean([R["TIDE-fast"][tk][0] for tk in test_keys if tk in R.get("TIDE-fast", {})])
        cfs = np.mean([R["Concat+FS"][tk][0] for tk in test_keys if tk in R.get("Concat+FS", {})])
        hfs = np.mean([R["HyperNet+FS"][tk][0] for tk in test_keys if tk in R.get("HyperNet+FS", {})])
        orc = np.mean([R["Oracle"][tk][0] for tk in test_keys if tk in R.get("Oracle", {})])
        win = tidef_v > cfs and tidef_v > hfs
        if win: n_pass += 1
        tag = "PASS" if win else "FAIL"
        log(f"  [{tag}] {ek}: TIDE-F={tidef_v:.0f} TIDE={tide_v:.0f} Concat={cfs:.0f} Hyper={hfs:.0f} Oracle={orc:.0f}")

    log(f"\n  Result: {n_pass}/{len(results)} environments PASS")
    if n_pass >= 3:
        log(f"  >>> SUCCESS: Compositional generalization thesis validated!")
    else:
        log(f"  >>> Need more investigation")

    # Save results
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
            "data_eff": v.get("data_eff", {}),
            "tnorm_mean": v["tnorm_mean"],
            "tnorm_std": v["tnorm_std"],
        }
    with open("results/results_compositional.json", "w") as f:
        json.dump(jout, f, indent=2, default=_s)
    log(f"  Saved results/results_compositional.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.flush(); LOG.close()
