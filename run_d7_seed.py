#!/usr/bin/env python3
"""
d=7 multi-seed variant. Reuses cached oracle experts (SEED=42 PPO) and
re-trains only CoGATE + Concat with a user-supplied BC/adaptation seed.
Evaluates zero-shot and few-shot for both methods. Writes results to
results/results_d7_s{SEED}.json.

Usage:  python run_d7_seed.py <SEED>
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

if len(sys.argv) < 2:
    print("Usage: python run_d7_seed.py <SEED>"); sys.exit(1)
SEED = int(sys.argv[1])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG = open(f"run_log_d7_s{SEED}.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

import gymnasium as gym
from stable_baselines3 import PPO
from src.envs import set_multi_physics
from src.models import ContextLoRAPolicy
from src.training import train_bc, train_context_lora, calibrate_context_lora, fewshot_finetune

D_THETA = 7; BC_EPOCHS = 200; ADAPT_EPOCHS = 200
FS_EPOCHS = 30; FS_LR = 5e-3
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
        t = CENTER[:]; t[i] = vals_i[0]; t[j] = vals_j[-1]
        thetas.append(t)
    combos_3 = [(0, 1, 2), (0, 3, 4), (1, 5, 6), (2, 4, 5), (3, 5, 6)]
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


def load_expert(theta_vec):
    tag = f"{ENV_ID}_7d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{PPO_STEPS//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    if not os.path.exists(path):
        return None
    return PPO.load(path, device="cpu")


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
    log(f"  d=7 multi-seed run: SEED={SEED}")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    env = make_env(); od = env.observation_space.shape[0]; ad = env.action_space.shape[0]
    lo = env.action_space.low.copy(); hi = env.action_space.high.copy(); env.close()

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    log(f"  Train configs: {len(train_thetas)}   Test configs: {len(test_thetas)}")

    # 1. Load cached experts
    log("\n[1] Loading cached experts")
    all_thetas = train_thetas + test_thetas
    experts = {}
    missing = []
    for tv in all_thetas:
        ppo = load_expert(tv)
        if ppo is not None:
            experts[tuple(tv)] = ppo
        else:
            missing.append(ts(tv))
    log(f"  Loaded {len(experts)}/{len(all_thetas)} experts")
    if missing:
        log(f"  FATAL: missing {len(missing)} experts: {missing[:3]}...")
        return

    # 2. Collect training demos
    log("\n[2] Collecting training demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ss, aa = collect_demos(experts[tuple(tv)], tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0); tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  Total train samples: {len(S_np)}")

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)
    del all_S, all_A, all_T, S_np, A_np; gc.collect()

    # 3. Train CoGATE with this seed
    RANK = 8
    log(f"\n[3] Training CoGATE-r{RANK} (SEED={SEED})")
    set_seed(SEED)
    cogate = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)
    for p in cogate.adapt_params(): p.requires_grad = False
    train_bc(cogate, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cogate.parameters(): p.requires_grad = True
    train_context_lora(cogate, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
    log(f"  CoGATE adapt params: {cogate.n_adapt_params()}")

    # 4. Train Concat with this seed
    log(f"\n[4] Training Concat (SEED={SEED})")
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
        if (ep + 1) % 100 == 0: log(f"    ep={ep+1}  loss={avg:.5f}")
    if best[1]: concat.load_state_dict(best[1])
    log(f"  Concat params: {sum(p.numel() for p in concat.parameters())}")

    # 5. Evaluate
    log(f"\n[5] Evaluation on {len(test_thetas)} test configs")
    R = {"Oracle": {}, "CoGATE-zero": {}, "Concat-zero": {},
         "CoGATE-fs": {}, "Concat-fs": {}}

    for tv in test_thetas:
        tk = ts(tv)
        n_axes = sum(1 for i in range(D_THETA) if abs(tv[i] - CENTER[i]) > 1e-6)

        # Oracle
        m, s = eval_ppo(experts[tuple(tv)], tv)
        R["Oracle"][tk] = {"mean": m, "std": s}

        # Zero-shot
        fn_g = mk_fn_cond(cogate, tv, tnorm_mean, tnorm_std, lo, hi)
        m, s = eval_fn(fn_g, tv); R["CoGATE-zero"][tk] = {"mean": m, "std": s}
        fn_c = mk_fn_cond(concat, tv, tnorm_mean, tnorm_std, lo, hi)
        m, s = eval_fn(fn_c, tv); R["Concat-zero"][tk] = {"mean": m, "std": s}

        # Collect few-shot data
        ss, aa = collect_demos(experts[tuple(tv)], tv, n_ep=N_FS_DEMO)
        Sf_g = torch.FloatTensor(ss)
        Af_g = torch.FloatTensor(aa)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf_g = torch.FloatTensor(np.tile(tn, (len(ss), 1)))

        # CoGATE few-shot (on CPU for stability)
        cogate_cpu = copy.deepcopy(cogate).cpu()
        fm = calibrate_context_lora(cogate_cpu, Sf_g, Af_g, Tf_g,
                                     n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
        fn_gfs = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        m, s = eval_fn(fn_gfs, tv); R["CoGATE-fs"][tk] = {"mean": m, "std": s}
        del fm, cogate_cpu

        # Concat few-shot (GPU, faster)
        Sf_c = Sf_g.to(DEVICE); Af_c = Af_g.to(DEVICE); Tf_c = Tf_g.to(DEVICE)
        fm2 = fewshot_finetune(concat, Sf_c, Af_c, Tf_c, n_epochs=FS_EPOCHS,
                               lr=FS_LR, cond=True, device=DEVICE)
        fn_cfs = mk_fn_cond(fm2, tv, tnorm_mean, tnorm_std, lo, hi)
        m, s = eval_fn(fn_cfs, tv); R["Concat-fs"][tk] = {"mean": m, "std": s}
        del fm2, Sf_c, Af_c, Tf_c, Sf_g, Af_g, Tf_g
        torch.cuda.empty_cache()

        log(f"  [{n_axes}ax] {tk}: CGz={R['CoGATE-zero'][tk]['mean']:.0f} "
            f"Cz={R['Concat-zero'][tk]['mean']:.0f} "
            f"CGf={R['CoGATE-fs'][tk]['mean']:.0f} "
            f"Cf={R['Concat-fs'][tk]['mean']:.0f} "
            f"Orc={R['Oracle'][tk]['mean']:.0f}")

    # 6. Summary
    all_keys = list(R['Oracle'].keys())
    keys_2ax = [k for k in all_keys if k.count(',') == 1]
    keys_3ax = [k for k in all_keys if k.count(',') >= 2]

    for subset_name, subset_keys in [("All", all_keys), ("2-axis", keys_2ax), ("3-axis", keys_3ax)]:
        orc_sub = np.mean([R['Oracle'][tk]['mean'] for tk in subset_keys])
        log(f"\n  {subset_name} ({len(subset_keys)}, orc={orc_sub:.0f}):")
        for method in ["Oracle", "CoGATE-zero", "Concat-zero", "CoGATE-fs", "Concat-fs"]:
            vals = [R[method][tk]['mean'] for tk in subset_keys]
            avg = np.mean(vals)
            log(f"    {method:<15} {avg:>8.0f} {avg/orc_sub*100:>6.1f}%")

    # Save
    out_path = f"results/results_d7_s{SEED}.json"
    with open(out_path, "w") as f:
        json.dump(R, f, indent=2)
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
        LOG.close()
        sys.exit(1)
    finally:
        LOG.close()
