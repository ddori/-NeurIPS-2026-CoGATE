#!/usr/bin/env python3
"""
Humanoid multi-seed: 3 seeds x 2 ranks (8, 16).
Reuses cached SAC experts. Only repeats [4]-[8].
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAC_DEVICE = "cuda"

LOG = open("run_log_humanoid_ms.txt", "a", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

from src.models import ContextLoRAPolicy, ConcatPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora, fewshot_finetune
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import SAC

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3
N_DEMO = 30
CENTER_STEPS = 1_000_000
FINETUNE_STEPS = 300_000
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

SEEDS = [42, 123, 456]
RANKS = [8, 16]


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

def make_env(cfg, theta_vec=None, seed=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec)))
    if seed is not None:
        env.reset(seed=seed)
    return env

def env_dims(cfg):
    env = make_env(cfg); od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    lo, hi = env.action_space.low.copy(), env.action_space.high.copy(); env.close()
    return od, ad, lo, hi

def expert_path(theta_vec, tag):
    return os.path.join("experts", f"Humanoid-v4_sac_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{tag}.zip")

def eval_sac(ppo, cfg, theta_vec, n_ep=10, seed=None):
    env = make_env(cfg, theta_vec, seed=seed); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def collect_demos(sac, cfg, theta_vec, n_ep, seed=None):
    env = make_env(cfg, theta_vec, seed=seed); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = sac.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close(); return np.array(ss), np.array(aa)

def eval_fn(fn, cfg, theta_vec, n_ep=20, seed=None):
    env = make_env(cfg, theta_vec, seed=seed); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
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


def run_bc_eval(seed, rank, experts, cfg, od, ad, lo, hi, train_thetas, test_thetas):
    """Run one (seed, rank) combo: demos + BC + CoGATE(rank) + Concat + eval."""
    out_path = f"results/results_humanoid_ms_s{seed}_r{rank}.json"
    if os.path.exists(out_path):
        log(f"\n[SKIP] {out_path} already exists")
        return

    log(f"\n{'='*60}")
    log(f"  seed={seed}, rank={rank}")
    log(f"{'='*60}")
    set_seed(seed)

    # Train demos
    log(f"  [demos] collecting train demos...")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        if tuple(tv) not in experts:
            log(f"    skip missing expert: {ts(tv)}"); continue
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=N_DEMO, seed=seed)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0); tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"    {len(S_np)} train samples")

    # Few-shot demos
    fs_data = {}
    for tv in test_thetas:
        if tuple(tv) not in experts: continue
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20, seed=seed+1)
        fs_data[tuple(tv)] = (ss, aa)

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)

    # CoGATE
    log(f"  [CoGATE] BC + adapter (rank={rank})...")
    set_seed(seed)
    cogate = ContextLoRAPolicy(od, ad, rank=rank, d_theta=D_THETA, gate_type='factored').to(DEVICE)
    for p in cogate.adapt_params(): p.requires_grad = False
    train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cogate.parameters(): p.requires_grad = True
    l = train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"    loss={l:.6f}")

    # Concat
    log(f"  [Concat] BC...")
    set_seed(seed)
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"    loss={l:.6f}")

    del S_all, A_all, T_all, S_np, A_np, T_norm; torch.cuda.empty_cache(); gc.collect()

    # Eval
    log(f"  [Eval]")
    R = {}
    for tv in test_thetas:
        if tuple(tv) not in experts: continue
        tk = ts(tv)
        orc = eval_sac(experts[tuple(tv)], cfg, tv, n_ep=20, seed=seed+2)
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss); Af = torch.FloatTensor(aa)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1)))

        fn_cg = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_z = eval_fn(fn_cg, cfg, tv, seed=seed+3)

        cogate_cpu = copy.deepcopy(cogate).cpu()
        fm = calibrate_context_lora(cogate_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
        fn_cg_fs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_f = eval_fn(fn_cg_fs, cfg, tv, seed=seed+4)
        del fm, cogate_cpu

        fn_cc = mk_fn_cond(concat, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_z = eval_fn(fn_cc, cfg, tv, seed=seed+5)

        concat_cpu = copy.deepcopy(concat).cpu()
        fm_cc = fewshot_finetune(concat_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, cond=True, device="cpu")
        fn_cc_fs = mk_fn_cond(fm_cc, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_f = eval_fn(fn_cc_fs, cfg, tv, seed=seed+6)
        del fm_cc, concat_cpu

        R[tk] = {
            "Oracle": {"mean": orc[0], "std": orc[1]},
            "CoGATE-0": {"mean": cg_z[0], "std": cg_z[1]},
            "CoGATE-FS": {"mean": cg_f[0], "std": cg_f[1]},
            "Concat-0": {"mean": cc_z[0], "std": cc_z[1]},
            "Concat-FS": {"mean": cc_f[0], "std": cc_f[1]},
        }
        p = lambda x: x / max(orc[0], 1) * 100
        log(f"    {tk}: orc={orc[0]:.0f} CGz={cg_z[0]:.0f}({p(cg_z[0]):.0f}%) CGf={cg_f[0]:.0f}({p(cg_f[0]):.0f}%) CCz={cc_z[0]:.0f}({p(cc_z[0]):.0f}%) CCf={cc_f[0]:.0f}({p(cc_f[0]):.0f}%)")
        del Sf, Af, Tf; torch.cuda.empty_cache(); gc.collect()

    cgz = sum(1 for k in R if R[k]["CoGATE-0"]["mean"] > R[k]["Concat-0"]["mean"])
    cgf = sum(1 for k in R if R[k]["CoGATE-FS"]["mean"] > R[k]["Concat-FS"]["mean"])
    log(f"  [Summary] Zero CG={cgz}/{len(R)}, Few CG={cgf}/{len(R)}")

    with open(out_path, "w") as f:
        json.dump(R, f, indent=2)
    log(f"  Saved to {out_path}")

    del cogate, concat, fs_data; torch.cuda.empty_cache(); gc.collect()


def main():
    cfg = dict(env_id="Humanoid-v4")
    log("=" * 60)
    log(f"  Humanoid MULTI-SEED (seeds={SEEDS}, ranks={RANKS})")
    log("=" * 60)

    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()

    # Load all cached experts (once)
    log("\n[Load experts]")
    center_path = expert_path(CENTER, f"{CENTER_STEPS//1000}k_center")
    experts = {tuple(CENTER): SAC.load(center_path, device=SAC_DEVICE)}
    all_nc = [tv for tv in (train_thetas + test_thetas) if tv != CENTER]
    seen = set([tuple(CENTER)])
    for tv in all_nc:
        k = tuple(tv)
        if k in seen: continue
        seen.add(k)
        path = expert_path(tv, f"ft{FINETUNE_STEPS//1000}k")
        if os.path.exists(path):
            experts[k] = SAC.load(path, device=SAC_DEVICE)
        else:
            log(f"  [WARN] missing expert: {ts(tv)}")
    log(f"  Loaded {len(experts)} experts")

    # Multi-seed loop
    for rank in RANKS:
        for seed in SEEDS:
            try:
                run_bc_eval(seed, rank, experts, cfg, od, ad, lo, hi, train_thetas, test_thetas)
            except Exception as e:
                log(f"  [FAILED] seed={seed} rank={rank}: {type(e).__name__}: {e}")
                log(traceback.format_exc())
                torch.cuda.empty_cache(); gc.collect()

    log(f"\n{'='*60}\n  ALL DONE\n{'='*60}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
