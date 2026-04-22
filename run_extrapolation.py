#!/usr/bin/env python3
"""
Q3 response: Extrapolation experiment.
Tests CoGATE on θ values OUTSIDE the training range.
Training range: gravity [-14, -6], mass [0.75, 1.3], friction [0.5, 2.0], etc.
Extrapolation: gravity=-4, -18; mass=0.5, 1.6; friction=0.3, 3.0

For each extrapolated value, we:
1. Train a PPO oracle (if not cached)
2. Evaluate CoGATE zero-shot (using gate trained on interpolation range only)
3. Evaluate CoGATE few-shot
4. Compare vs Concat baseline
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

LOG = open("run_log_extrapolation.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

from src.models import ContextLoRAPolicy, ConcatPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora, fewshot_finetune
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
N_DEMO = 30; PPO_STEPS = 1_000_000
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

# Extrapolation test values (outside training range)
EXTRAP_CONFIGS = [
    # Single-axis extrapolation
    {"name": "gra=-4.0 (extrap)", "theta": [-4.0, 1.0, 1.0, 1.0, 1.0]},
    {"name": "gra=-18.0 (extrap)", "theta": [-18.0, 1.0, 1.0, 1.0, 1.0]},
    {"name": "mas=0.5 (extrap)", "theta": [-9.81, 0.5, 1.0, 1.0, 1.0]},
    {"name": "mas=1.6 (extrap)", "theta": [-9.81, 1.6, 1.0, 1.0, 1.0]},
    {"name": "fri=0.3 (extrap)", "theta": [-9.81, 1.0, 0.3, 1.0, 1.0]},
    {"name": "fri=3.0 (extrap)", "theta": [-9.81, 1.0, 3.0, 1.0, 1.0]},
    # Multi-axis extrapolation (one axis extrapolated + one interpolated)
    {"name": "gra=-4.0,mas=1.3 (mix)", "theta": [-4.0, 1.3, 1.0, 1.0, 1.0]},
    {"name": "gra=-18.0,fri=0.5 (mix)", "theta": [-18.0, 1.0, 0.5, 1.0, 1.0]},
    {"name": "mas=0.5,dam=2.0 (mix)", "theta": [-9.81, 0.5, 1.0, 2.0, 1.0]},
]

# Interpolation controls (inside training range, for comparison)
INTERP_CONFIGS = [
    {"name": "gra=-8.0 (interp)", "theta": [-8.0, 1.0, 1.0, 1.0, 1.0]},
    {"name": "gra=-12.0 (interp)", "theta": [-12.0, 1.0, 1.0, 1.0, 1.0]},
    {"name": "mas=0.9 (interp)", "theta": [-9.81, 0.9, 1.0, 1.0, 1.0]},
    {"name": "fri=1.0 (interp)", "theta": [-9.81, 1.0, 1.0, 1.0, 1.0]},  # center baseline
    {"name": "fri=1.5 (interp)", "theta": [-9.81, 1.0, 1.5, 1.0, 1.0]},
]


def make_train_thetas():
    thetas = [CENTER[:]]
    for i, pname in enumerate(PARAM_NAMES):
        for v in AXIS_VALUES[pname]:
            if v == CENTER[i]: continue
            t = CENTER[:]; t[i] = v; thetas.append(t)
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

def expert_path(env_id, theta_vec):
    tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{PPO_STEPS//1000}k"
    return os.path.join("experts", f"{tag}.zip")

def load_or_train_expert(cfg, theta_vec):
    """Load cached expert or train new one."""
    path = expert_path(cfg["env_id"], theta_vec)
    if os.path.exists(path):
        log(f"    Loading cached expert: {os.path.basename(path)}")
        return PPO.load(path, device=PPO_DEVICE)

    log(f"    Training new expert: {os.path.basename(path)} ({PPO_STEPS//1000}k steps)...")
    tv = theta_vec
    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(PARAM_NAMES, tv)))
        return e
    venv = make_vec_env(_mk, n_envs=8)
    model = PPO("MlpPolicy", venv, verbose=0, device=DEVICE,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=PPO_STEPS)
    model.save(path)
    venv.close()
    # Reload on CPU for inference
    return PPO.load(path, device=PPO_DEVICE)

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
    model_eval = copy.deepcopy(model).cpu().eval()
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn])
            return model_eval(s, t).squeeze(0).numpy().clip(lo, hi)
    return fn

def mk_fn_concat(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    model_eval = copy.deepcopy(model).cpu().eval()
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn])
            return model_eval(s, t).squeeze(0).numpy().clip(lo, hi)
    return fn


def main():
    cfg = dict(env_id="HalfCheetah-v4")
    RANK = 8  # Use r=8 (best factored setting)
    log("=" * 60)
    log("  Extrapolation Experiment (HC-5D, r=8)")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    all_test_configs = EXTRAP_CONFIGS + INTERP_CONFIGS

    # 1. Train/load oracles for ALL test configs
    log("\n[1] Training/loading oracle experts")
    oracles = {}
    for tc in all_test_configs:
        tv = tc["theta"]
        ppo = load_or_train_expert(cfg, tv)
        orc_ret = eval_ppo(ppo, cfg, tv)
        oracles[tc["name"]] = {"ppo": ppo, "ret": orc_ret}
        log(f"    {tc['name']}: oracle={orc_ret[0]:.0f}±{orc_ret[1]:.0f}")
        gc.collect()

    # 2. Collect training demos (axis-only, same as main experiment)
    log("\n[2] Collecting training demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ppo = PPO.load(expert_path(cfg["env_id"], tv), device=PPO_DEVICE)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        del ppo; gc.collect()

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  Train: {len(S_np)} samples, tnorm_mean={tnorm_mean}, tnorm_std={tnorm_std}")
    del all_S, all_A, all_T

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)

    # 3. Train CoGATE (r=8, factored)
    log(f"\n[3] Training CoGATE (r={RANK}, factored)")
    set_seed(SEED)
    cogate = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)
    for p in cogate.adapt_params(): p.requires_grad = False
    train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cogate.parameters(): p.requires_grad = True
    l = train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"  CoGATE loss={l:.6f}")

    # 4. Train Concat baseline
    log(f"\n[4] Training Concat baseline")
    set_seed(SEED)
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"  Concat loss={l:.6f}")

    del S_all, A_all, T_all, S_np, A_np, T_norm; torch.cuda.empty_cache(); gc.collect()

    # 5. Evaluate on all test configs
    log(f"\n[5] Evaluation")
    results = {}

    for tc in all_test_configs:
        tv = tc["theta"]
        name = tc["name"]
        orc_ret = oracles[name]["ret"]
        orc_ppo = oracles[name]["ppo"]

        # Collect few-shot data
        ss_fs, aa_fs = collect_demos(orc_ppo, cfg, tv, n_ep=20)
        Sf = torch.FloatTensor(ss_fs)
        Af = torch.FloatTensor(aa_fs)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss_fs), 1)))

        # CoGATE zero-shot
        fn_cg = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_z = eval_fn(fn_cg, cfg, tv)

        # CoGATE few-shot (CPU)
        cogate_cpu = copy.deepcopy(cogate).cpu()
        fm = calibrate_context_lora(cogate_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
        fn_cg_fs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_f = eval_fn(fn_cg_fs, cfg, tv)
        del fm, cogate_cpu

        # Concat zero-shot
        fn_cc = mk_fn_concat(concat, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_z = eval_fn(fn_cc, cfg, tv)

        # Concat few-shot (CPU)
        concat_cpu = copy.deepcopy(concat).cpu()
        fm_cc = fewshot_finetune(concat_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, cond=True, device="cpu")
        fn_cc_fs = mk_fn_concat(fm_cc, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_f = eval_fn(fn_cc_fs, cfg, tv)
        del fm_cc, concat_cpu

        pct_cg_z = cg_z[0] / max(orc_ret[0], 1) * 100
        pct_cg_f = cg_f[0] / max(orc_ret[0], 1) * 100
        pct_cc_z = cc_z[0] / max(orc_ret[0], 1) * 100
        pct_cc_f = cc_f[0] / max(orc_ret[0], 1) * 100

        results[name] = {
            "theta": tv,
            "oracle": {"mean": orc_ret[0], "std": orc_ret[1]},
            "cogate_zero": {"mean": cg_z[0], "std": cg_z[1], "pct": pct_cg_z},
            "cogate_few": {"mean": cg_f[0], "std": cg_f[1], "pct": pct_cg_f},
            "concat_zero": {"mean": cc_z[0], "std": cc_z[1], "pct": pct_cc_z},
            "concat_few": {"mean": cc_f[0], "std": cc_f[1], "pct": pct_cc_f},
        }
        log(f"  {name}: orc={orc_ret[0]:.0f} CG-z={cg_z[0]:.0f}({pct_cg_z:.0f}%) CG-f={cg_f[0]:.0f}({pct_cg_f:.0f}%) CC-z={cc_z[0]:.0f}({pct_cc_z:.0f}%) CC-f={cc_f[0]:.0f}({pct_cc_f:.0f}%)")
        del Sf, Af, Tf; torch.cuda.empty_cache(); gc.collect()

    # 6. Summary
    log(f"\n{'='*60}")
    log(f"  Summary")
    log(f"{'='*60}")

    for group_name, configs in [("Extrapolation", EXTRAP_CONFIGS), ("Interpolation", INTERP_CONFIGS)]:
        log(f"\n  {group_name}:")
        log(f"  {'Config':<30} {'Oracle':>7} {'CG-z%':>7} {'CG-f%':>7} {'CC-z%':>7} {'CC-f%':>7}")
        log(f"  {'-'*70}")
        for tc in configs:
            r = results[tc["name"]]
            log(f"  {tc['name']:<30} {r['oracle']['mean']:>7.0f} {r['cogate_zero']['pct']:>6.1f}% {r['cogate_few']['pct']:>6.1f}% {r['concat_zero']['pct']:>6.1f}% {r['concat_few']['pct']:>6.1f}%")

    with open("results/results_extrapolation.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"\nSaved to results/results_extrapolation.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
