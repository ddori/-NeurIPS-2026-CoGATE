#!/usr/bin/env python3
"""
Multi-seed experiment: Run main HalfCheetah-5D results with 3 seeds.
Reports mean±std across seeds for CoGATE (r=8, factored) and Concat.
Addresses reviewer concern about single-seed results.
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

LOG = open("run_log_multiseed.txt", "w", encoding="utf-8")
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

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3
N_DEMO = 30; RANK = 8
SEEDS = [42, 123, 7]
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
    model_eval = copy.deepcopy(model).cpu().eval()
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn])
            return model_eval(s, t).squeeze(0).numpy().clip(lo, hi)
    return fn

def ts(tv):
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"


def main():
    cfg = dict(env_id="HalfCheetah-v4")
    log("=" * 60)
    log(f"  Multi-seed experiment (HC-5D, r={RANK}, seeds={SEEDS})")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()

    # 1. Collect demos (same across seeds — oracle is fixed)
    log("\n[1] Collecting demos (shared across seeds)")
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

    fs_data = {}
    for tv in test_thetas:
        ppo = load_expert(cfg, tv)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)
        del ppo; gc.collect()

    # Oracle eval (only once)
    oracle_rets = {}
    for tv in test_thetas:
        ppo = load_expert(cfg, tv)
        oracle_rets[ts(tv)] = eval_ppo(ppo, cfg, tv)
        del ppo; gc.collect()

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)

    # Per-seed results
    seed_results = {seed: {} for seed in SEEDS}

    for seed in SEEDS:
        log(f"\n{'='*60}")
        log(f"  Seed = {seed}")
        log(f"{'='*60}")

        # Train CoGATE
        log(f"  Training CoGATE (r={RANK}, factored)...")
        set_seed(seed)
        cogate = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)
        for p in cogate.adapt_params(): p.requires_grad = False
        train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
        for p in cogate.parameters(): p.requires_grad = True
        train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)

        # Train Concat
        log(f"  Training Concat...")
        set_seed(seed)
        concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
        train_bc(concat, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)

        # Evaluate
        log(f"  Evaluating...")
        for tv in test_thetas:
            tk = ts(tv)

            # CoGATE zero
            fn = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
            cg_z = eval_fn(fn, cfg, tv)

            # CoGATE few-shot (CPU)
            ss, aa = fs_data[tuple(tv)]
            Sf = torch.FloatTensor(ss); Af = torch.FloatTensor(aa)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1)))
            cogate_cpu = copy.deepcopy(cogate).cpu()
            fm = calibrate_context_lora(cogate_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
            fn_fs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            cg_f = eval_fn(fn_fs, cfg, tv)
            del fm, cogate_cpu

            # Concat zero
            fn_cc = mk_fn_cond(concat, tv, tnorm_mean, tnorm_std, lo, hi)
            cc_z = eval_fn(fn_cc, cfg, tv)

            # Concat few-shot (CPU)
            concat_cpu = copy.deepcopy(concat).cpu()
            fm_cc = fewshot_finetune(concat_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, cond=True, device="cpu")
            fn_cc_fs = mk_fn_cond(fm_cc, tv, tnorm_mean, tnorm_std, lo, hi)
            cc_f = eval_fn(fn_cc_fs, cfg, tv)
            del fm_cc, concat_cpu, Sf, Af, Tf

            seed_results[seed][tk] = {
                "cogate_zero": cg_z[0], "cogate_few": cg_f[0],
                "concat_zero": cc_z[0], "concat_few": cc_f[0],
            }
            log(f"    {tk}: CG-z={cg_z[0]:.0f} CG-f={cg_f[0]:.0f} CC-z={cc_z[0]:.0f} CC-f={cc_f[0]:.0f}")
            torch.cuda.empty_cache(); gc.collect()

        del cogate, concat; torch.cuda.empty_cache(); gc.collect()

    # Aggregate across seeds
    log(f"\n{'='*60}")
    log(f"  Aggregated Results (mean ± std across {len(SEEDS)} seeds)")
    log(f"{'='*60}")

    all_keys = list(oracle_rets.keys())
    keys_2ax = [k for k in all_keys if k.count(',') == 1]
    keys_3ax = [k for k in all_keys if k.count(',') == 2]

    summary = {}
    for subset_name, subset_keys in [("All", all_keys), ("2-axis", keys_2ax), ("3-axis", keys_3ax)]:
        orc_avg = np.mean([oracle_rets[tk][0] for tk in subset_keys])
        log(f"\n  {subset_name} ({len(subset_keys)} configs, oracle_avg={orc_avg:.0f}):")
        log(f"  {'Method':<15} {'Zero %Orc':>15} {'Few %Orc':>15}")
        log(f"  {'-'*48}")

        for method in ["cogate", "concat"]:
            zero_pcts = []
            few_pcts = []
            for seed in SEEDS:
                z_avg = np.mean([seed_results[seed][tk][f"{method}_zero"] for tk in subset_keys])
                f_avg = np.mean([seed_results[seed][tk][f"{method}_few"] for tk in subset_keys])
                zero_pcts.append(z_avg / orc_avg * 100)
                few_pcts.append(f_avg / orc_avg * 100)
            z_mean, z_std = np.mean(zero_pcts), np.std(zero_pcts)
            f_mean, f_std = np.mean(few_pcts), np.std(few_pcts)
            log(f"  {method:<15} {z_mean:>6.1f}±{z_std:>4.1f}% {f_mean:>6.1f}±{f_std:>4.1f}%")
            summary[f"{method}_{subset_name}"] = {
                "zero_mean": z_mean, "zero_std": z_std,
                "few_mean": f_mean, "few_std": f_std,
            }

    # Save
    output = {
        "seeds": SEEDS,
        "oracle": {tk: {"mean": v[0], "std": v[1]} for tk, v in oracle_rets.items()},
        "per_seed": {str(s): r for s, r in seed_results.items()},
        "summary": summary,
    }
    with open("results/results_multiseed.json", "w") as f:
        json.dump(output, f, indent=2)
    log(f"\nSaved to results/results_multiseed.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
