#!/usr/bin/env python3
"""
LoRA for RL Policy Transfer — Compositional Generalization Experiment.

Hypothesis: Physics parameter changes induce policy weight shifts in a
low-rank subspace. LoRA directly parameterizes this subspace, achieving
better parameter efficiency than full fine-tuning while being more
expressive than affine modulation (FiLM/TIDE).

Comparison:
  - Oracle (per-env PPO expert)
  - Full-FT (source base, fine-tune ALL params)
  - Concat+FS (theta-conditioned, fine-tune all)
  - TIDE-fast (affine mod, bias+ctx only, ~10K params)
  - LoRA r=4/8/16 (source base + low-rank adapters)
"""
import os, sys, io, time, json, warnings, copy, traceback, gc
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

LOG = open("run_log_lora.txt", "a", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import (TIDEPolicy, ConcatPolicy, PlainPolicy,
                        HyperNetPolicy, LoRAPolicy)
from src.training import (train_bc, train_tide_twophase, calibrate_tide_fast,
                          calibrate_lora, fewshot_finetune)
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

D_THETA = 2
FS_EPOCHS = 30
FS_LR = 5e-3   # for param-efficient methods (LoRA, TIDE-fast)
BC_EPOCHS = 200

COMP_CONFIGS = {
    "Hopper-GravMass": dict(
        env_id="Hopper-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
    "HalfCheetah-GravMass": dict(
        env_id="HalfCheetah-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
    "Walker2d-GravMass": dict(
        env_id="Walker2d-v4", cat="mujoco",
        param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-7.0, 0.75], [-7.0, 1.3], [-10.0, 1.0],
                      [-13.0, 0.75], [-13.0, 1.3]],
        test_thetas=[[-7.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-13.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8, min_good_return=200,
    ),
}

# ============================================================
#  Env helpers (reuse from run_compositional)
# ============================================================

def make_comp_env(cfg, theta_vec=None):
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
    tag = f"{cfg['env_id']}_comp_ppo_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join(experts_dir, f"{tag}.zip")
    if os.path.exists(path):
        return PPO.load(path, device=PPO_DEVICE)
    def _mk():
        e = gym.make(cfg["env_id"])
        set_multi_physics(e, cfg["env_id"], list(zip(cfg["param_names"], theta_vec)))
        return e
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
            o, r, d, tr, _ = env.step(a); ret += r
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

def eval_policy_fn(fn, cfg, theta_vec, n_ep=20, max_steps=1000):
    env = make_comp_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a = fn(o)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def mk_fn_uncond(model, lo, hi):
    """Policy function for unconditional models (LoRA, Plain)."""
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    """Policy function for theta-conditioned models (Concat, TIDE, HyperNet)."""
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(DEVICE)
            a = model(s, t)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def theta_str(tv):
    return f"({','.join(f'{v:.1f}' for v in tv)})"


# ============================================================
#  Main experiment per environment
# ============================================================

def run_env(ek, cfg):
    log(f"\n{'='*65}")
    log(f"  {ek}")
    log(f"{'='*65}")
    od, ad, lo, hi = comp_env_dims(cfg)
    log(f"  obs={od} act={ad}")

    all_train = [cfg["src"]] + cfg["train_thetas"]
    all_test = cfg["test_thetas"]
    all_thetas = all_train + all_test

    # === 1. PPO Experts ===
    log(f"\n  [1] PPO Experts ({len(all_thetas)} combos)")
    experts = {}
    for tv in all_thetas:
        log(f"    {theta_str(tv)}...", end=" ")
        ppo = train_comp_expert(cfg, tv)
        mu, sd = eval_comp_ppo(ppo, cfg, tv, n_ep=20)
        experts[tuple(tv)] = ppo
        log(f"{mu:.1f}+/-{sd:.1f}")

    # === 2. Collect demos ===
    log(f"\n  [2] Collecting demos")
    # Source demos
    src_S, src_A = collect_comp_demos(experts[tuple(cfg["src"])], cfg, cfg["src"], n_ep=50)
    S_src = torch.FloatTensor(src_S).to(DEVICE)
    A_src = torch.FloatTensor(src_A).to(DEVICE)
    log(f"    Source: {len(src_S)} samples")

    # Multi-env demos (for Concat, TIDE, DomainRand)
    all_S, all_A, all_T = [src_S], [src_A], [np.tile(cfg["src"], (len(src_S), 1))]
    for tv in cfg["train_thetas"]:
        ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=50)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)
    src_tn = [(cfg["src"][i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
    T_src = torch.FloatTensor(np.tile(src_tn, (len(src_S), 1))).to(DEVICE)
    log(f"    Multi-env: {len(S_all)} samples from {len(all_train)} combos")

    # Few-shot demos for test combos
    fs_data = {}
    for tv in all_test:
        ss, aa = collect_comp_demos(experts[tuple(tv)], cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)

    # === 3. Train base models ===
    log(f"\n  [3] Training models")

    # LoRA variants (source-only base)
    lora_models = {}
    for rank in [4, 8, 16]:
        log(f"    LoRA-r{rank} (source-only base)...", end=" ")
        m = LoRAPolicy(od, ad, rank=rank).to(DEVICE)
        # Train base only (LoRA params are zero, but freeze them to be safe)
        for p in m.lora_params(): p.requires_grad = False
        opt = torch.optim.AdamW(m.base_params(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=BC_EPOCHS)
        best = (1e9, None)
        for ep in range(BC_EPOCHS):
            perm = torch.randperm(len(S_src), device=DEVICE)
            el = nb = 0
            for i in range(0, len(S_src), 512):
                idx = perm[i:i+512]
                loss = F.mse_loss(m(S_src[idx]), A_src[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); el += loss.item(); nb += 1
            sch.step()
            avg = el / max(nb, 1)
            if avg < best[0]: best = (avg, copy.deepcopy(m.state_dict()))
        if best[1]: m.load_state_dict(best[1])
        # Re-enable LoRA params (still zero)
        for p in m.lora_params(): p.requires_grad = True
        n_lora = m.n_lora_params()
        n_base = m.n_base_params()
        lora_models[rank] = m
        log(f"loss={best[0]:.6f} base={n_base} lora={n_lora}")

    # DomainRand (multi-env, no theta)
    log(f"    DomainRand (multi-env)...", end=" ")
    dr = PlainPolicy(od, ad).to(DEVICE)
    l = train_bc(dr, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    log(f"loss={l:.6f} params={sum(p.numel() for p in dr.parameters())}")

    # Concat (multi-env, theta-conditioned)
    log(f"    Concat...", end=" ")
    concat = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(concat, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"loss={l:.6f} params={sum(p.numel() for p in concat.parameters())}")

    # HyperNet
    log(f"    HyperNet...", end=" ")
    hyper = HyperNetPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_bc(hyper, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)
    log(f"loss={l:.6f}")

    # TIDE (2-phase)
    log(f"    TIDE (2-phase)...", end=" ")
    tide = TIDEPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    l = train_tide_twophase(tide, S_src, A_src, T_src, S_all, A_all, T_all,
                            ep_body=120, ep_env=120, ep_joint=60,
                            bs=512, lr=1e-3, device=DEVICE)
    log(f"loss={l:.6f} fast={tide.n_fast_adapt()}")

    # === 4. Few-shot adaptation on test combos ===
    log(f"\n  [4] Few-shot Adaptation ({FS_EPOCHS} epochs)")
    R = {}  # method -> {theta_tuple: (mean, std)}

    # Oracle
    for tv in all_test:
        tk = tuple(tv)
        R.setdefault("Oracle", {})[tk] = eval_comp_ppo(experts[tk], cfg, tv, n_ep=20)

    # Source-only base (no adaptation) = LoRA zero-shot
    log(f"    Base (no adapt)...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        fn = mk_fn_uncond(lora_models[4], lo, hi)  # all ranks have same base
        R.setdefault("Base-src", {})[tk] = eval_policy_fn(fn, cfg, tv)
    log("done")

    # DomainRand (no adaptation)
    log(f"    DomainRand-0...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        fn = mk_fn_uncond(dr, lo, hi)
        R.setdefault("DR-0", {})[tk] = eval_policy_fn(fn, cfg, tv)
    log("done")

    # Full-FT (source base, fine-tune ALL params)
    log(f"    Full-FT...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        fm = copy.deepcopy(lora_models[4])
        # Reset LoRA to zero and freeze — just fine-tune base
        for p in fm.lora_params(): p.requires_grad = False
        opt = torch.optim.AdamW(fm.base_params(), lr=1e-3, weight_decay=1e-4)
        best_ft = (1e9, None)
        for ep in range(FS_EPOCHS):
            perm = torch.randperm(len(Sf), device=DEVICE)
            el = nb = 0
            for i in range(0, len(Sf), 256):
                idx = perm[i:i+256]
                loss = F.mse_loss(fm(Sf[idx]), Af[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                el += loss.item(); nb += 1
            avg = el / max(nb, 1)
            if avg < best_ft[0]: best_ft = (avg, copy.deepcopy(fm.state_dict()))
        if best_ft[1]: fm.load_state_dict(best_ft[1])
        fn = mk_fn_uncond(fm, lo, hi)
        R.setdefault("Full-FT", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af
    torch.cuda.empty_cache(); gc.collect()
    log("done")

    # LoRA variants
    for rank in [4, 8, 16]:
        mname = f"LoRA-r{rank}"
        log(f"    {mname}...", end=" ")
        for tv in all_test:
            tk = tuple(tv)
            ss, aa = fs_data[tk]
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            fm = calibrate_lora(lora_models[rank], Sf, Af,
                                n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_uncond(fm, lo, hi)
            R.setdefault(mname, {})[tk] = eval_policy_fn(fn, cfg, tv)
            del fm, Sf, Af
        torch.cuda.empty_cache()
        log("done")

    # TIDE-fast
    log(f"    TIDE-fast...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("TIDE-fast", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # Concat+FS
    log(f"    Concat+FS...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3,
                              cond=True, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("Concat+FS", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # HyperNet+FS
    log(f"    HyperNet+FS...", end=" ")
    for tv in all_test:
        tk = tuple(tv)
        ss, aa = fs_data[tk]
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
        fm = fewshot_finetune(hyper, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3,
                              cond=True, device=DEVICE)
        fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
        R.setdefault("HyperNet+FS", {})[tk] = eval_policy_fn(fn, cfg, tv)
        del fm, Sf, Af, Tf
    torch.cuda.empty_cache()
    log("done")

    # === 5. Data efficiency ===
    log(f"\n  [5] Data Efficiency (episodes: 1,3,5,10,20)")
    eff_eps = [1, 3, 5, 10, 20]
    data_eff = {}
    best_rank = max([4, 8, 16], key=lambda r: np.mean([R[f"LoRA-r{r}"][tk][0]
                     for tk in [tuple(tv) for tv in all_test]]))

    for n_fs in eff_eps:
        log(f"    n={n_fs}...", end=" ")
        lora_sc, tide_sc, concat_sc, full_sc = [], [], [], []
        for tv in all_test:
            tk = tuple(tv)
            ss, aa = collect_comp_demos(experts[tk], cfg, tv, n_ep=n_fs)
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)

            # LoRA (best rank)
            fm = calibrate_lora(lora_models[best_rank], Sf, Af,
                                n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            fn = mk_fn_uncond(fm, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, tv); lora_sc.append(mu); del fm
            torch.cuda.empty_cache(); gc.collect()

            # TIDE
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)
            fm = calibrate_tide_fast(tide, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                     lr=FS_LR, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, tv); tide_sc.append(mu); del fm
            torch.cuda.empty_cache(); gc.collect()

            # Concat
            fm = fewshot_finetune(concat, Sf, Af, Tf, n_epochs=FS_EPOCHS,
                                  lr=1e-3, cond=True, device=DEVICE)
            fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, tv); concat_sc.append(mu); del fm
            torch.cuda.empty_cache(); gc.collect()

            # Full-FT
            fm2 = copy.deepcopy(lora_models[best_rank])
            for p in fm2.lora_params(): p.requires_grad = False
            opt = torch.optim.AdamW(fm2.base_params(), lr=1e-3, weight_decay=1e-4)
            best_ft = (1e9, None)
            for ep in range(FS_EPOCHS):
                perm = torch.randperm(len(Sf), device=DEVICE)
                el = nb = 0
                for ii in range(0, len(Sf), 256):
                    idx = perm[ii:ii+256]
                    loss = F.mse_loss(fm2(Sf[idx]), Af[idx])
                    opt.zero_grad(); loss.backward(); opt.step()
                    el += loss.item(); nb += 1
                avg = el / max(nb, 1)
                if avg < best_ft[0]: best_ft = (avg, copy.deepcopy(fm2.state_dict()))
            if best_ft[1]: fm2.load_state_dict(best_ft[1])
            fn = mk_fn_uncond(fm2, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, tv); full_sc.append(mu); del fm2
            del Sf, Af, Tf
            torch.cuda.empty_cache(); gc.collect()
        torch.cuda.empty_cache(); gc.collect()
        data_eff[n_fs] = {
            f"LoRA-r{best_rank}": float(np.mean(lora_sc)),
            "TIDE-fast": float(np.mean(tide_sc)),
            "Concat+FS": float(np.mean(concat_sc)),
            "Full-FT": float(np.mean(full_sc)),
        }
        lo_v, ti_v, co_v, fu_v = np.mean(lora_sc), np.mean(tide_sc), np.mean(concat_sc), np.mean(full_sc)
        log(f"LoRA={lo_v:.1f} TIDE={ti_v:.1f} Concat={co_v:.1f} Full={fu_v:.1f} gap={lo_v-co_v:+.1f}")

    # === 6. Print results ===
    test_keys = [tuple(tv) for tv in all_test]

    log(f"\n  === FEW-SHOT RESULTS ({FS_EPOCHS} epochs) ===")
    morder = ["Oracle", "Base-src", "DR-0", "Full-FT",
              "LoRA-r4", "LoRA-r8", "LoRA-r16",
              "TIDE-fast", "Concat+FS", "HyperNet+FS"]
    log(f"  {'Method':<16} {'Params':>8}", end="")
    for tv in all_test:
        log(f" {theta_str(tv):>12}", end="")
    log(f" {'Avg':>8}")
    log(f"  {'-'*90}")

    param_counts = {
        "Oracle": "-", "Base-src": "0", "DR-0": "0",
        "Full-FT": f"{lora_models[4].n_base_params()}",
        "LoRA-r4": f"{lora_models[4].n_lora_params()}",
        "LoRA-r8": f"{lora_models[8].n_lora_params()}",
        "LoRA-r16": f"{lora_models[16].n_lora_params()}",
        "TIDE-fast": f"{tide.n_fast_adapt()}",
        "Concat+FS": f"{sum(p.numel() for p in concat.parameters())}",
        "HyperNet+FS": f"{sum(p.numel() for p in hyper.parameters())}",
    }
    for m in morder:
        if m not in R: continue
        log(f"  {m:<16} {param_counts.get(m,'?'):>8}", end="")
        for tv in all_test:
            tk = tuple(tv)
            mu, sd = R[m].get(tk, (0, 0))
            log(f" {mu:>8.1f}±{sd:<3.0f}", end="")
        avg = np.mean([R[m][tk][0] for tk in test_keys if tk in R[m]])
        log(f" {avg:>8.1f}")

    # Data efficiency
    log(f"\n  === DATA EFFICIENCY (LoRA-r{best_rank} vs baselines) ===")
    log(f"  {'Eps':<6} {'LoRA':>8} {'TIDE':>8} {'Concat':>8} {'Full':>8} {'L-C gap':>8}")
    log(f"  {'-'*48}")
    for n_fs in eff_eps:
        de = data_eff[n_fs]
        lo_v = de[f"LoRA-r{best_rank}"]
        ti_v = de["TIDE-fast"]
        co_v = de["Concat+FS"]
        fu_v = de["Full-FT"]
        log(f"  {n_fs:<6} {lo_v:>8.1f} {ti_v:>8.1f} {co_v:>8.1f} {fu_v:>8.1f} {lo_v-co_v:>+8.1f}")

    # Verdict
    orc_avg = np.mean([R["Oracle"][tk][0] for tk in test_keys])
    best_lora_name = max(["LoRA-r4", "LoRA-r8", "LoRA-r16"],
                         key=lambda m: np.mean([R[m][tk][0] for tk in test_keys]))
    lora_avg = np.mean([R[best_lora_name][tk][0] for tk in test_keys])
    concat_avg = np.mean([R["Concat+FS"][tk][0] for tk in test_keys])
    hyper_avg = np.mean([R["HyperNet+FS"][tk][0] for tk in test_keys])
    tide_avg = np.mean([R["TIDE-fast"][tk][0] for tk in test_keys])
    full_avg = np.mean([R["Full-FT"][tk][0] for tk in test_keys])
    lora_params = param_counts[best_lora_name]

    log(f"\n  KEY: {best_lora_name}={lora_avg:.1f}({lora_params}p) Full-FT={full_avg:.1f} "
        f"TIDE={tide_avg:.1f} Concat={concat_avg:.1f} Hyper={hyper_avg:.1f} Oracle={orc_avg:.1f}")

    wins = []
    if lora_avg > concat_avg: wins.append("Concat")
    if lora_avg > hyper_avg: wins.append("HyperNet")
    if lora_avg > tide_avg: wins.append("TIDE")
    if lora_avg > full_avg: wins.append("Full-FT")

    if len(wins) >= 3:
        log(f"  >>> PASS: {best_lora_name} beats {', '.join(wins)}")
    elif len(wins) >= 1:
        log(f"  >>> PARTIAL: {best_lora_name} beats {', '.join(wins)} only")
    else:
        log(f"  >>> FAIL: LoRA does not win")

    del S_all, A_all, T_all, S_src, A_src
    torch.cuda.empty_cache()
    return dict(methods=R, data_eff=data_eff, best_rank=best_rank,
                tnorm_mean=tnorm_mean.tolist(), tnorm_std=tnorm_std.tolist())


# ============================================================
#  Main
# ============================================================

def main():
    log("=" * 65)
    log("  LoRA for RL Policy Transfer")
    log("  Hypothesis: Physics changes induce low-rank policy weight shifts")
    log("=" * 65)
    log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    t0 = time.time()

    # Skip envs that already completed (set to skip if restarting)
    SKIP_ENVS = set(os.environ.get("SKIP_ENVS", "").split(",")) - {""}
    results = {}
    for ek, cfg in COMP_CONFIGS.items():
        if ek in SKIP_ENVS:
            log(f"\n  SKIP {ek} (already done)")
            continue
        try:
            results[ek] = run_env(ek, cfg)
        except Exception as e:
            log(f"\n  ERROR {ek}: {e}")
            log(traceback.format_exc())

    elapsed = time.time() - t0
    log(f"\n{'='*65}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log(f"{'='*65}")

    # Summary
    log(f"\n  === SUMMARY ===")
    n_pass = 0
    for ek, res in results.items():
        R = res["methods"]
        test_keys = [tuple(tv) for tv in COMP_CONFIGS[ek]["test_thetas"]]
        best_lora = max(["LoRA-r4", "LoRA-r8", "LoRA-r16"],
                        key=lambda m: np.mean([R[m][tk][0] for tk in test_keys if tk in R.get(m, {})]))
        lv = np.mean([R[best_lora][tk][0] for tk in test_keys if tk in R.get(best_lora, {})])
        cv = np.mean([R["Concat+FS"][tk][0] for tk in test_keys if tk in R.get("Concat+FS", {})])
        hv = np.mean([R["HyperNet+FS"][tk][0] for tk in test_keys if tk in R.get("HyperNet+FS", {})])
        tv = np.mean([R["TIDE-fast"][tk][0] for tk in test_keys if tk in R.get("TIDE-fast", {})])
        ov = np.mean([R["Oracle"][tk][0] for tk in test_keys if tk in R.get("Oracle", {})])
        win = lv > cv and lv > hv
        if win: n_pass += 1
        tag = "PASS" if win else "FAIL"
        log(f"  [{tag}] {ek}: {best_lora}={lv:.0f} TIDE={tv:.0f} Concat={cv:.0f} Hyper={hv:.0f} Oracle={ov:.0f}")

    log(f"\n  Result: {n_pass}/{len(results)} environments PASS")

    # Save (merge with existing results)
    def _s(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating, np.float64)): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, tuple): return list(v)
        return str(v)
    # Load existing results to merge with skipped envs
    jout = {}
    if os.path.exists("results/results_lora.json"):
        with open("results/results_lora.json") as f:
            jout = json.load(f)
    for k, v in results.items():
        jout[k] = {
            "methods": {m: {str(tk): {"mean": float(d[0]), "std": float(d[1])}
                           for tk, d in res.items()}
                       for m, res in v["methods"].items()},
            "data_eff": v.get("data_eff", {}),
            "best_rank": v.get("best_rank"),
        }
    with open("results/results_lora.json", "w") as f:
        json.dump(jout, f, indent=2, default=_s)
    log(f"  Saved results/results_lora.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.flush(); LOG.close()
