#!/usr/bin/env python3
"""
W5 response: d=7 experiment on HalfCheetah.
Extends 5D physics to 7D by adding actuator_gear_scale and geom_size_scale.
Trains oracle experts, CoGATE, Concat baseline on 7D parameter space.

Training set: 2d+1 = 15 configs (center + 2 perturbations per axis)
Test set: multi-axis combinations (2-axis and 3-axis)
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG = open("run_log_d7.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.envs import set_multi_physics
from src.models import ContextLoRAPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora

D_THETA = 7; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; SEED = 42
N_DEMO = 50; N_FS_DEMO = 20; PPO_STEPS = 1_000_000
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale",
               "armature_scale", "actuator_gear_scale", "geom_size_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0],
    "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0],
    "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
    "actuator_gear_scale": [0.5, 1.0, 1.5],
    "geom_size_scale": [0.8, 1.0, 1.2],
}

ENV_ID = "HalfCheetah-v4"


def make_train_thetas():
    """2d+1 = 15 configs: center + 2 per axis."""
    thetas = [CENTER[:]]
    for i, pname in enumerate(PARAM_NAMES):
        for v in AXIS_VALUES[pname]:
            if v == CENTER[i]: continue
            t = CENTER[:]; t[i] = v; thetas.append(t)
    return thetas


def make_test_thetas():
    """Multi-axis test: sample 2-axis and 3-axis combinations."""
    thetas = []
    # 2-axis: all pairs, pick one non-center per axis
    for i, j in itertools.combinations(range(D_THETA), 2):
        vals_i = [v for v in AXIS_VALUES[PARAM_NAMES[i]] if v != CENTER[i]]
        vals_j = [v for v in AXIS_VALUES[PARAM_NAMES[j]] if v != CENTER[j]]
        t = CENTER[:]; t[i] = vals_i[0]; t[j] = vals_j[-1]
        thetas.append(t)
    # 3-axis: select a few representative combos
    combos_3 = [
        (0, 1, 2),  # gravity, mass, friction
        (0, 3, 4),  # gravity, damping, armature
        (1, 5, 6),  # mass, actuator, geom_size
        (2, 4, 5),  # friction, armature, actuator
        (3, 5, 6),  # damping, actuator, geom_size
    ]
    for idx_tuple in combos_3:
        t = CENTER[:]
        for idx in idx_tuple:
            vals = [v for v in AXIS_VALUES[PARAM_NAMES[idx]] if v != CENTER[idx]]
            t[idx] = vals[0]
        thetas.append(t)
    return thetas


def ts(tv):
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"


def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)


def make_env(theta_vec=None):
    env = gym.make(ENV_ID)
    if theta_vec is not None:
        set_multi_physics(env, ENV_ID, list(zip(PARAM_NAMES, theta_vec)))
    return env


def train_expert(theta_vec):
    tag = f"{ENV_ID}_7d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{PPO_STEPS//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    if os.path.exists(path):
        return PPO.load(path, device="cpu")

    log(f"    Training expert for {ts(theta_vec)}...")
    def _mk():
        return make_env(theta_vec)

    for attempt, lr in enumerate([3e-4, 1e-4, 5e-5]):
        try:
            venv = make_vec_env(_mk, n_envs=8)
            model = PPO("MlpPolicy", venv, verbose=0, device="cuda",
                        learning_rate=lr, n_steps=2048, batch_size=256,
                        n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
            model.learn(total_timesteps=PPO_STEPS)
            model.save(path); venv.close()
            return PPO.load(path, device="cpu")
        except (ValueError, RuntimeError) as e:
            log(f"    Attempt {attempt+1} failed (lr={lr}): {e}")
            try: venv.close()
            except: pass
            torch.cuda.empty_cache(); gc.collect()
    log(f"    WARN: All attempts failed for {ts(theta_vec)}, skipping")
    return None


def collect_demos(ppo, theta_vec, n_ep):
    env = make_env(theta_vec); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close(); return np.array(ss), np.array(aa)


def eval_ppo(ppo, theta_vec, n_ep=20):
    env = make_env(theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))


def eval_fn(fn, theta_vec, n_ep=20):
    env = make_env(theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))


def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi, eval_device="cpu"):
    model_eval = copy.deepcopy(model).to(eval_device).eval()
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(eval_device)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(eval_device)
            return model_eval(s, t).squeeze(0).numpy().clip(lo, hi)
    return fn


class ConcatPolicy(torch.nn.Module):
    """Concatenation baseline: pi(s, theta)."""
    def __init__(self, od, ad, h=256, d_theta=7):
        super().__init__()
        self.l1 = torch.nn.Linear(od + d_theta, h)
        self.l2 = torch.nn.Linear(h, h)
        self.l3 = torch.nn.Linear(h, h)
        self.ln1 = torch.nn.LayerNorm(h)
        self.ln2 = torch.nn.LayerNorm(h)
        self.ln3 = torch.nn.LayerNorm(h)
        self.out = torch.nn.Linear(h, ad)

    def forward(self, s, t):
        x = torch.cat([s, t], dim=-1)
        x = F.elu(self.ln1(self.l1(x)))
        r = x
        x = F.elu(self.ln2(self.l2(x)))
        x = x + r; r = x
        x = F.elu(self.ln3(self.l3(x)))
        x = x + r
        return self.out(x)


def main():
    log("=" * 60)
    log(f"  d=7 Experiment: {ENV_ID}")
    log(f"  Params: {', '.join(PARAM_NAMES)}")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    env = make_env(); od = env.observation_space.shape[0]; ad = env.action_space.shape[0]
    lo = env.action_space.low.copy(); hi = env.action_space.high.copy(); env.close()
    log(f"  obs_dim={od}, act_dim={ad}")

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    log(f"  Train configs: {len(train_thetas)} (2d+1={2*D_THETA+1})")
    log(f"  Test configs: {len(test_thetas)}")

    # 1. Train oracle experts for ALL configs
    log("\n[1] Training oracle experts")
    all_thetas = train_thetas + test_thetas
    experts = {}
    for tv in all_thetas:
        ppo = train_expert(tv)
        if ppo is not None:
            experts[tuple(tv)] = ppo
        else:
            log(f"    Skipping {ts(tv)} (training failed)")

    # 2. Collect demos
    log("\n[2] Collecting demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        if tuple(tv) not in experts: continue
        ss, aa = collect_demos(experts[tuple(tv)], tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  Total train samples: {len(S_np)}")

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)
    del all_S, all_A, all_T, S_np, A_np; gc.collect()

    # 3. Train CoGATE (factored, r=4)
    RANK = 4
    log(f"\n[3] Training CoGATE (d_theta={D_THETA}, r={RANK})")
    set_seed(SEED)
    cogate = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)

    # Phase 1: BC base
    log("  Phase 1: BC base...")
    for p in cogate.adapt_params(): p.requires_grad = False
    train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cogate.parameters(): p.requires_grad = True

    # Phase 2: Adapt
    log("  Phase 2: Gates + LoRA...")
    train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"  CoGATE adapt params: {cogate.n_adapt_params()}")

    # 4. Train Concat baseline
    log(f"\n[4] Training Concat baseline (d_theta={D_THETA})")
    set_seed(SEED)
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    opt = torch.optim.AdamW(concat.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=BC_EPOCHS + ADAPT_EPOCHS)
    best = (1e9, None)
    for ep in range(BC_EPOCHS + ADAPT_EPOCHS):
        perm = torch.randperm(len(S_all), device=DEVICE)
        el = nb = 0
        for i in range(0, len(S_all), 512):
            idx = perm[i:i+512]
            loss = F.mse_loss(concat(S_all[idx], T_all[idx]), A_all[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(concat.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(concat.state_dict()))
    if best[1]: concat.load_state_dict(best[1])
    n_concat = sum(p.numel() for p in concat.parameters())
    log(f"  Concat params: {n_concat}")

    # 5. Evaluate
    log(f"\n[5] Evaluation on {len(test_thetas)} test configs")

    # Collect few-shot data
    fs_data = {}
    for tv in test_thetas:
        if tuple(tv) not in experts: continue
        ss, aa = collect_demos(experts[tuple(tv)], tv, n_ep=N_FS_DEMO)
        fs_data[tuple(tv)] = (ss, aa)

    R = {}
    for tv in test_thetas:
        if tuple(tv) not in experts or tuple(tv) not in fs_data:
            log(f"  Skipping {ts(tv)} (no expert)")
            continue
        tk = ts(tv)
        n_axes = sum(1 for i in range(D_THETA) if abs(tv[i] - CENTER[i]) > 1e-6)

        # Oracle
        R.setdefault("Oracle", {})[tk] = eval_ppo(experts[tuple(tv)], tv)

        # CoGATE zero-shot
        fn = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("CoGATE-zero", {})[tk] = eval_fn(fn, tv)

        # Concat zero-shot
        fn_c = mk_fn_cond(concat, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("Concat-zero", {})[tk] = eval_fn(fn_c, tv)

        # CoGATE few-shot (on CPU for CUDA stability)
        ss, aa = fs_data[tuple(tv)]
        Sf = torch.FloatTensor(ss)
        Af = torch.FloatTensor(aa)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1)))
        cogate_cpu = copy.deepcopy(cogate).cpu()
        fm = calibrate_context_lora(cogate_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
        fn_fs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("CoGATE-fs", {})[tk] = eval_fn(fn_fs, tv)
        del fm, cogate_cpu, Sf, Af, Tf; torch.cuda.empty_cache()

        log(f"  [{n_axes}-axis] {tk}: CG-z={R['CoGATE-zero'][tk][0]:.0f} "
            f"Cat-z={R['Concat-zero'][tk][0]:.0f} CG-fs={R['CoGATE-fs'][tk][0]:.0f} "
            f"Oracle={R['Oracle'][tk][0]:.0f}")

    # 6. Summary
    oracle_avg = np.mean([v[0] for v in R["Oracle"].values()])
    all_keys = list(R['Oracle'].keys())
    keys_2ax = [k for k in all_keys if k.count(',') == 1]
    keys_3ax = [k for k in all_keys if k.count(',') >= 2]

    for subset_name, subset_keys in [("All", all_keys), ("2-axis", keys_2ax), ("3-axis", keys_3ax)]:
        orc_sub = np.mean([R['Oracle'][tk][0] for tk in subset_keys])
        log(f"\n  {subset_name} ({len(subset_keys)} configs, oracle_avg={orc_sub:.0f}):")
        log(f"  {'Method':<18} {'Avg':>8} {'%Orc':>6}")
        log(f"  {'-'*34}")
        for method in ["Oracle", "CoGATE-zero", "Concat-zero", "CoGATE-fs"]:
            if method in R:
                avg = np.mean([R[method][tk][0] for tk in subset_keys])
                log(f"  {method:<18} {avg:>8.0f} {avg/orc_sub*100:>5.1f}%")

    # Save
    jout = {m: {tk: {"mean": float(v[0]), "std": float(v[1])} for tk, v in tv_dict.items()}
            for m, tv_dict in R.items()}
    with open("results/results_d7.json", "w") as f:
        json.dump(jout, f, indent=2)
    log(f"\nSaved to results/results_d7.json")

    # Free experts
    del experts; gc.collect()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
