#!/usr/bin/env python3
"""
Humanoid-v4 5D experiment: CoGATE vs Concat on the most complex MuJoCo benchmark.
376-dim obs, 17-dim action, 17 joints.

Strategy: SAC (off-policy, sample-efficient for Humanoid) with SB3 zoo hyperparameters.
Center trained 1M steps, each physics config fine-tuned 300k steps.
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAC_DEVICE = "cuda"  # SAC benefits from GPU

LOG = open("run_log_humanoid.txt", "a", encoding="utf-8")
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
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
N_DEMO = 30; RANK = 16
CENTER_STEPS = 1_000_000
FINETUNE_STEPS = 300_000
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

# SAC hyperparameters: modified from SB3 zoo to avoid NaN during fine-tune
# (use_sde=True causes instability in extreme physics; use_sde=False is safer)
SAC_KWARGS = dict(
    learning_rate=3e-4, batch_size=256, buffer_size=300_000,
    tau=0.005, learning_starts=10_000, train_freq=1, gradient_steps=1,
    use_sde=False,
    policy_kwargs=dict(net_arch=[400, 300]),
)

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

def expert_path(theta_vec, tag):
    return os.path.join("experts", f"Humanoid-v4_sac_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{tag}.zip")

def eval_sac(ppo, cfg, theta_vec, n_ep=10):
    env = make_env(cfg, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def train_center(cfg):
    path = expert_path(CENTER, f"{CENTER_STEPS//1000}k_center")
    if os.path.exists(path):
        log(f"  Loading cached center: {os.path.basename(path)}")
        m = SAC.load(path, device=SAC_DEVICE)
        ret = eval_sac(m, cfg, CENTER)
        log(f"  Center: {ret[0]:.0f}+/-{ret[1]:.0f}")
        return m

    log(f"  Training center SAC ({CENTER_STEPS//1000}k steps)...")
    env = make_env(cfg)
    model = SAC("MlpPolicy", env, verbose=0, device=SAC_DEVICE, **SAC_KWARGS)
    model.learn(total_timesteps=CENTER_STEPS, progress_bar=False)
    os.makedirs("experts", exist_ok=True)
    model.save(path)
    env.close()

    m = SAC.load(path, device=SAC_DEVICE)
    ret = eval_sac(m, cfg, CENTER)
    log(f"  Center: {ret[0]:.0f}+/-{ret[1]:.0f}")
    return m

def finetune(cfg, theta_vec, center_path):
    path = expert_path(theta_vec, f"ft{FINETUNE_STEPS//1000}k")
    if os.path.exists(path):
        log(f"    Loading cached: {os.path.basename(path)}")
        return SAC.load(path, device=SAC_DEVICE)

    log(f"    Fine-tune: {os.path.basename(path)}...")
    tv = theta_vec
    env = make_env(cfg, tv)
    model = SAC.load(center_path, env=env, device=SAC_DEVICE)
    model.learn(total_timesteps=FINETUNE_STEPS, progress_bar=False)
    model.save(path)
    env.close()

    m = SAC.load(path, device=SAC_DEVICE)
    ret = eval_sac(m, cfg, tv)
    log(f"    Return: {ret[0]:.0f}+/-{ret[1]:.0f}")
    return m

def collect_demos(sac, cfg, theta_vec, n_ep):
    env = make_env(cfg, theta_vec); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = sac.predict(o, deterministic=True)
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
    cfg = dict(env_id="Humanoid-v4")
    log("=" * 60)
    log(f"  Humanoid-v4 5D Experiment (SAC, r={RANK})")
    log(f"  Strategy: {CENTER_STEPS//1000}k SAC center + {FINETUNE_STEPS//1000}k fine-tune")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    od, ad, lo, hi = env_dims(cfg)
    log(f"[Dims] obs={od}, act={ad}")
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    log(f"[Setup] {len(train_thetas)} train, {len(test_thetas)} test")

    # 1. Center
    log("\n[1] Center expert (SAC)")
    center_sac = train_center(cfg)
    center_path = expert_path(CENTER, f"{CENTER_STEPS//1000}k_center")
    del center_sac; gc.collect(); torch.cuda.empty_cache()

    # 2. Fine-tune
    log("\n[2] Fine-tuning")
    all_thetas = train_thetas + test_thetas
    unique = []; seen = set()
    for tv in all_thetas:
        k = tuple(tv)
        if k not in seen: seen.add(k); unique.append(tv)
    unique_ft = [tv for tv in unique if tv != CENTER]
    log(f"  {len(unique_ft)} configs to fine-tune + center")

    experts = {tuple(CENTER): SAC.load(center_path, device=SAC_DEVICE)}
    failed = []
    for tv in unique_ft:
        try:
            experts[tuple(tv)] = finetune(cfg, tv, center_path)
        except Exception as e:
            log(f"    FAILED {ts(tv)}: {type(e).__name__}: {str(e)[:200]}")
            failed.append(tv)
        gc.collect(); torch.cuda.empty_cache()
    if failed:
        log(f"  [Warning] {len(failed)} fine-tunes failed: {[ts(tv) for tv in failed]}")

    # 3. Oracles (skip test thetas whose expert failed)
    log("\n[3] Oracle eval")
    oracle_rets = {}
    valid_test_thetas = [tv for tv in test_thetas if tuple(tv) in experts]
    for tv in valid_test_thetas:
        ret = eval_sac(experts[tuple(tv)], cfg, tv, n_ep=20)
        oracle_rets[ts(tv)] = ret
        log(f"  {ts(tv)}: oracle={ret[0]:.0f}+/-{ret[1]:.0f}")

    # 4. Train demos (skip failed train experts)
    log("\n[4] Training demos")
    all_S, all_A, all_T = [], [], []
    valid_train_thetas = [tv for tv in train_thetas if tuple(tv) in experts]
    if len(valid_train_thetas) < len(train_thetas):
        log(f"  [Warning] skipping {len(train_thetas)-len(valid_train_thetas)} failed train experts")
    for tv in valid_train_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0); tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  {len(S_np)} samples")
    del all_S, all_A, all_T

    # Few-shot demos (only valid test thetas)
    log("\n[5] Few-shot demos")
    fs_data = {}
    for tv in valid_test_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    del experts; gc.collect(); torch.cuda.empty_cache()

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)

    # CoGATE
    log(f"\n[6] Training CoGATE")
    set_seed(SEED)
    cogate = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)
    for p in cogate.adapt_params(): p.requires_grad = False
    train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cogate.parameters(): p.requires_grad = True
    l = train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"  loss={l:.6f}")

    # Concat
    log(f"\n[7] Training Concat")
    set_seed(SEED)
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"  loss={l:.6f}")

    del S_all, A_all, T_all, S_np, A_np, T_norm; torch.cuda.empty_cache(); gc.collect()

    # Eval (skip failed test thetas)
    log(f"\n[8] Evaluation")
    R = {}
    for tv in valid_test_thetas:
        tk = ts(tv); orc = oracle_rets[tk]
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss); Af = torch.FloatTensor(aa)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1)))

        fn_cg = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_z = eval_fn(fn_cg, cfg, tv)

        cogate_cpu = copy.deepcopy(cogate).cpu()
        fm = calibrate_context_lora(cogate_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
        fn_cg_fs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        cg_f = eval_fn(fn_cg_fs, cfg, tv)
        del fm, cogate_cpu

        fn_cc = mk_fn_cond(concat, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_z = eval_fn(fn_cc, cfg, tv)

        concat_cpu = copy.deepcopy(concat).cpu()
        fm_cc = fewshot_finetune(concat_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, cond=True, device="cpu")
        fn_cc_fs = mk_fn_cond(fm_cc, tv, tnorm_mean, tnorm_std, lo, hi)
        cc_f = eval_fn(fn_cc_fs, cfg, tv)
        del fm_cc, concat_cpu

        R[tk] = {
            "Oracle": {"mean": orc[0], "std": orc[1]},
            "CoGATE-0": {"mean": cg_z[0], "std": cg_z[1]},
            "CoGATE-FS": {"mean": cg_f[0], "std": cg_f[1]},
            "Concat-0": {"mean": cc_z[0], "std": cc_z[1]},
            "Concat-FS": {"mean": cc_f[0], "std": cc_f[1]},
        }
        p = lambda x: x / max(orc[0], 1) * 100
        log(f"  {tk}: orc={orc[0]:.0f} CGz={cg_z[0]:.0f}({p(cg_z[0]):.0f}%) CGf={cg_f[0]:.0f}({p(cg_f[0]):.0f}%) CCz={cc_z[0]:.0f}({p(cc_z[0]):.0f}%) CCf={cc_f[0]:.0f}({p(cc_f[0]):.0f}%)")
        del Sf, Af, Tf; torch.cuda.empty_cache(); gc.collect()

    # Summary
    log(f"\n{'='*60}\n  Summary\n{'='*60}")
    all_keys = list(oracle_rets.keys())
    keys_2 = [k for k in all_keys if k.count(',') == 1]
    keys_3 = [k for k in all_keys if k.count(',') == 2]
    for name, keys in [("All", all_keys), ("2-axis", keys_2), ("3-axis", keys_3)]:
        if not keys: continue
        orc_avg = np.mean([oracle_rets[k][0] for k in keys])
        log(f"\n  {name} ({len(keys)} configs, oracle_avg={orc_avg:.0f}):")
        for m, zk, fk in [("CoGATE", "CoGATE-0", "CoGATE-FS"), ("Concat", "Concat-0", "Concat-FS")]:
            z = np.mean([R[k][zk]["mean"] for k in keys])
            f = np.mean([R[k][fk]["mean"] for k in keys])
            log(f"    {m}: Zero={z:.0f}({z/orc_avg*100:.1f}%)  Few={f:.0f}({f/orc_avg*100:.1f}%)")
        cgz = sum(1 for k in keys if R[k]["CoGATE-0"]["mean"] > R[k]["Concat-0"]["mean"])
        cgf = sum(1 for k in keys if R[k]["CoGATE-FS"]["mean"] > R[k]["Concat-FS"]["mean"])
        log(f"    Wins: Zero CG={cgz}/{len(keys)}, Few CG={cgf}/{len(keys)}")

    out_path = f"results/results_humanoid_r{RANK}.json"
    with open(out_path, "w") as f:
        json.dump(R, f, indent=2)
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
