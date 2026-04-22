#!/usr/bin/env python3
"""
Final experiments: multi-seed robustness, data efficiency, zero-shot verification.
3 seeds x 3 envs. Methods: CL-r4, CL-r8 (ours), LoRA-r4, Concat+FS, Full-FT, Oracle.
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

LOG = open("run_log_final.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG)
    LOG.flush()

os.makedirs("experts", exist_ok=True)
os.makedirs("results", exist_ok=True)

from src.models import (ConcatPolicy, PlainPolicy, LoRAPolicy, ContextLoRAPolicy)
from src.training import (train_bc, train_context_lora, calibrate_lora,
                          calibrate_context_lora, fewshot_finetune)
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# Config
SEEDS = [42, 123, 456]
D_THETA = 2
BC_EPOCHS = 200
FS_EPOCHS = 30
FS_LR = 5e-3
DATA_EFF_EPS = [1, 3, 5, 10, 20]

COMP_CONFIGS = {
    "Hopper-GravMass": dict(
        env_id="Hopper-v4", param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8,
    ),
    "HalfCheetah-GravMass": dict(
        env_id="HalfCheetah-v4", param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-6.0, 0.75], [-6.0, 1.3], [-10.0, 1.0],
                      [-14.0, 0.75], [-14.0, 1.3]],
        test_thetas=[[-6.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-14.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8,
    ),
    "Walker2d-GravMass": dict(
        env_id="Walker2d-v4", param_names=["gravity", "mass_scale"],
        src=[-9.81, 1.0],
        train_thetas=[[-7.0, 0.75], [-7.0, 1.3], [-10.0, 1.0],
                      [-13.0, 0.75], [-13.0, 1.3]],
        test_thetas=[[-7.0, 1.0], [-10.0, 0.75], [-10.0, 1.3], [-13.0, 1.0]],
        ppo_steps=1_000_000, n_envs=8,
    ),
}

# ============================================================
#  Helpers
# ============================================================

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def make_comp_env(cfg, theta_vec=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(cfg["param_names"], theta_vec)))
    return env

def comp_env_dims(cfg):
    env = make_comp_env(cfg)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    lo, hi = env.action_space.low.copy(), env.action_space.high.copy()
    env.close()
    return od, ad, lo, hi

def train_comp_expert(cfg, theta_vec):
    tag = f"{cfg['env_id']}_comp_ppo_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{cfg['ppo_steps']//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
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
    model.save(path); venv.close()
    return model

def eval_comp_ppo(ppo, cfg, theta_vec, n_ep=20):
    env = make_comp_env(cfg, theta_vec)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def collect_demos_episodic(ppo, cfg, theta_vec, n_ep=50):
    """Returns list of (S, A) per episode for data efficiency subsampling."""
    env = make_comp_env(cfg, theta_vec)
    episodes = []
    for _ in range(n_ep):
        ss, aa = [], []
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy())
            o = o2
            if d or tr: break
        episodes.append((np.array(ss), np.array(aa)))
    env.close()
    return episodes

def merge_episodes(episodes):
    return np.concatenate([e[0] for e in episodes]), np.concatenate([e[1] for e in episodes])

def eval_policy_fn(fn, cfg, theta_vec, n_ep=20, track_lengths=False):
    env = make_comp_env(cfg, theta_vec)
    rets, lens = [], []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0; steps = 0
        for _ in range(1000):
            a = fn(o)
            o, r, d, tr, _ = env.step(a); ret += r; steps += 1
            if d or tr: break
        rets.append(ret); lens.append(steps)
    env.close()
    if track_lengths:
        return float(np.mean(rets)), float(np.std(rets)), float(np.mean(lens)), float(np.std(lens))
    return float(np.mean(rets)), float(np.std(rets))

def mk_fn_uncond(model, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            return model(s).squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn]).to(DEVICE)
            return model(s, t).squeeze(0).cpu().numpy().clip(lo, hi)
    return fn

def ts(tv):
    return f"({','.join(f'{v:.1f}' for v in tv)})"

# ============================================================
#  Per-seed per-env experiment
# ============================================================

def run_seed_env(seed, ek, cfg, experts, od, ad, lo, hi):
    set_seed(seed)
    is_walker = "Walker" in ek
    all_train = [cfg["src"]] + cfg["train_thetas"]

    # --- Collect demos ---
    train_eps = {}
    for tv in all_train:
        train_eps[tuple(tv)] = collect_demos_episodic(experts[tuple(tv)], cfg, tv, n_ep=50)

    src_S, src_A = merge_episodes(train_eps[tuple(cfg["src"])])
    S_src = torch.FloatTensor(src_S).to(DEVICE)
    A_src = torch.FloatTensor(src_A).to(DEVICE)

    all_S, all_A, all_T = [src_S], [src_A], [np.tile(cfg["src"], (len(src_S), 1))]
    for tv in cfg["train_thetas"]:
        ss, aa = merge_episodes(train_eps[tuple(tv)])
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_all = torch.FloatTensor((T_raw - tnorm_mean) / tnorm_std).to(DEVICE)

    fs_episodes = {}
    for tv in cfg["test_thetas"]:
        fs_episodes[tuple(tv)] = collect_demos_episodic(experts[tuple(tv)], cfg, tv, n_ep=20)

    # --- Train models ---
    # CL-r4
    cl4 = ContextLoRAPolicy(od, ad, rank=4, d_theta=D_THETA).to(DEVICE)
    for p in cl4.adapt_params(): p.requires_grad = False
    train_bc(cl4, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cl4.parameters(): p.requires_grad = True
    train_context_lora(cl4, S_all, A_all, T_all, n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)

    # CL-r8
    cl8 = ContextLoRAPolicy(od, ad, rank=8, d_theta=D_THETA).to(DEVICE)
    for p in cl8.adapt_params(): p.requires_grad = False
    train_bc(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in cl8.parameters(): p.requires_grad = True
    train_context_lora(cl8, S_all, A_all, T_all, n_epochs=BC_EPOCHS, lr=1e-3, device=DEVICE)

    # LoRA-r4 (source-only base)
    lora4 = LoRAPolicy(od, ad, rank=4).to(DEVICE)
    for p in lora4.lora_params(): p.requires_grad = False
    train_bc(lora4, S_src, A_src, torch.zeros(len(S_src), 1, device=DEVICE),
             n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
    for p in lora4.lora_params(): p.requires_grad = True

    # Concat (multi-env)
    concat_m = ConcatPolicy(od, ad, d_theta=D_THETA).to(DEVICE)
    train_bc(concat_m, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=True, device=DEVICE)

    # Plain (source-only, for Full-FT)
    plain_m = PlainPolicy(od, ad).to(DEVICE)
    train_bc(plain_m, S_src, A_src, torch.zeros(len(S_src), 1, device=DEVICE),
             n_epochs=BC_EPOCHS, cond=False, device=DEVICE)

    log(f"      Models trained")

    # --- Standard Evaluation ---
    R = {}
    zs_detail = {}

    for tv in cfg["test_thetas"]:
        tk = str(tuple(tv))

        # Oracle
        R.setdefault("Oracle", {})[tk] = eval_comp_ppo(experts[tuple(tv)], cfg, tv)

        # CL zero-shot
        for name, model in [("CL-r4-0", cl4), ("CL-r8-0", cl8)]:
            fn = mk_fn_cond(model, tv, tnorm_mean, tnorm_std, lo, hi)
            if is_walker:
                mu, sd, ml, sl = eval_policy_fn(fn, cfg, tv, track_lengths=True)
                R.setdefault(name, {})[tk] = (mu, sd)
                zs_detail.setdefault(name, {})[tk] = {"ret": mu, "std": sd, "ep_len": ml, "ep_len_std": sl}
            else:
                R.setdefault(name, {})[tk] = eval_policy_fn(fn, cfg, tv)

        # Few-shot data (full 20 episodes)
        ss, aa = merge_episodes(fs_episodes[tuple(tv)])
        Sf = torch.FloatTensor(ss).to(DEVICE)
        Af = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        # CL-r4 few-shot
        fm = calibrate_context_lora(cl4, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        R.setdefault("CL-r4", {})[tk] = eval_policy_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
        del fm

        # CL-r8 few-shot
        fm = calibrate_context_lora(cl8, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        R.setdefault("CL-r8", {})[tk] = eval_policy_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
        del fm

        # LoRA-r4
        fm = calibrate_lora(lora4, Sf, Af, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
        R.setdefault("LoRA-r4", {})[tk] = eval_policy_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        # Concat+FS
        fm = fewshot_finetune(concat_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=True, device=DEVICE)
        R.setdefault("Concat+FS", {})[tk] = eval_policy_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
        del fm

        # Full-FT
        fm = fewshot_finetune(plain_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=False, device=DEVICE)
        R.setdefault("Full-FT", {})[tk] = eval_policy_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
        del fm

        del Sf, Af, Tf

    log(f"      Standard eval done")

    # --- Data Efficiency ---
    DE = {}
    for n_ep in DATA_EFF_EPS:
        nk = f"n={n_ep}"
        DE[nk] = {}
        for tv in cfg["test_thetas"]:
            tk = str(tuple(tv))
            eps_sub = fs_episodes[tuple(tv)][:n_ep]
            ss, aa = merge_episodes(eps_sub)
            Sf = torch.FloatTensor(ss).to(DEVICE)
            Af = torch.FloatTensor(aa).to(DEVICE)
            tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

            # CL-r4
            fm = calibrate_context_lora(cl4, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            DE[nk].setdefault("CL-r4", {})[tk] = eval_policy_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
            del fm

            # LoRA-r4
            fm = calibrate_lora(lora4, Sf, Af, n_epochs=FS_EPOCHS, lr=FS_LR, device=DEVICE)
            DE[nk].setdefault("LoRA-r4", {})[tk] = eval_policy_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
            del fm

            # Concat+FS
            fm = fewshot_finetune(concat_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=True, device=DEVICE)
            DE[nk].setdefault("Concat+FS", {})[tk] = eval_policy_fn(mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi), cfg, tv)
            del fm

            # Full-FT
            fm = fewshot_finetune(plain_m, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=1e-3, cond=False, device=DEVICE)
            DE[nk].setdefault("Full-FT", {})[tk] = eval_policy_fn(mk_fn_uncond(fm, lo, hi), cfg, tv)
            del fm

            del Sf, Af, Tf

    log(f"      Data efficiency done")

    torch.cuda.empty_cache(); gc.collect()
    del S_all, A_all, T_all, S_src, A_src

    return {"standard": R, "data_eff": DE, "zero_shot_detail": zs_detail,
            "tnorm_mean": tnorm_mean.tolist(), "tnorm_std": tnorm_std.tolist()}


# ============================================================
#  Main
# ============================================================

def main():
    log("=" * 65)
    log("  Final Experiments: Multi-Seed + Data Efficiency + Zero-Shot")
    log("=" * 65)
    log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    log(f"[Seeds] {SEEDS}")
    t0 = time.time()

    all_results = {}

    for ek, cfg in COMP_CONFIGS.items():
        log(f"\n{'='*65}")
        log(f"  {ek}")
        log(f"{'='*65}")
        od, ad, lo, hi = comp_env_dims(cfg)
        log(f"  obs={od} act={ad}")

        # Load/train PPO experts (cached)
        all_thetas = [cfg["src"]] + cfg["train_thetas"] + cfg["test_thetas"]
        log(f"\n  [1] PPO Experts ({len(all_thetas)} combos)")
        experts = {}
        for tv in all_thetas:
            log(f"    {ts(tv)}...", end=" ")
            ppo = train_comp_expert(cfg, tv)
            mu, sd = eval_comp_ppo(ppo, cfg, tv)
            experts[tuple(tv)] = ppo
            log(f"{mu:.1f}+/-{sd:.1f}")

        # Run seeds
        seed_data = []
        for seed in SEEDS:
            log(f"\n  --- Seed {seed} ---")
            r = run_seed_env(seed, ek, cfg, experts, od, ad, lo, hi)
            seed_data.append(r)

            # Quick summary
            avgs = {m: np.mean([r["standard"][m][str(tuple(tv))][0]
                                for tv in cfg["test_thetas"]])
                    for m in r["standard"]}
            for m in ["Oracle", "CL-r4-0", "CL-r8-0", "CL-r4", "CL-r8", "LoRA-r4", "Concat+FS", "Full-FT"]:
                if m in avgs:
                    log(f"      {m:<12} {avgs[m]:>8.1f}")

        # === Aggregate ===
        test_keys = [str(tuple(tv)) for tv in cfg["test_thetas"]]
        methods = ["Oracle", "CL-r4-0", "CL-r8-0", "CL-r4", "CL-r8", "LoRA-r4", "Concat+FS", "Full-FT"]
        pcounts = {"Oracle": "-", "CL-r4-0": "48*", "CL-r8-0": "96*",
                   "CL-r4": "~6.2K", "CL-r8": "~12.5K",
                   "LoRA-r4": "~6.2K", "Concat+FS": "~137K", "Full-FT": "~137K"}

        log(f"\n  === AGGREGATED ({len(SEEDS)} seeds) ===")
        log(f"  {'Method':<12} {'Params':>8}", end="")
        for tv in cfg["test_thetas"]:
            log(f"  {ts(tv):>14}", end="")
        log(f"  {'Avg':>14}")
        log(f"  {'-'*110}")

        agg = {}
        for m in methods:
            if m not in seed_data[0]["standard"]:
                continue
            log(f"  {m:<12} {pcounts.get(m,'?'):>8}", end="")
            per_theta = []
            for tk in test_keys:
                vals = [sd["standard"][m][tk][0] for sd in seed_data if tk in sd["standard"].get(m, {})]
                mu, std = np.mean(vals), np.std(vals)
                log(f"  {mu:>8.1f}±{std:<5.1f}", end="")
                per_theta.append(mu)
            # Overall avg ± std across seeds
            seed_avgs = [np.mean([sd["standard"][m][tk][0] for tk in test_keys])
                         for sd in seed_data]
            overall_mu, overall_std = np.mean(seed_avgs), np.std(seed_avgs)
            log(f"  {overall_mu:>8.1f}±{overall_std:<5.1f}")
            agg[m] = {"mean": overall_mu, "std": overall_std, "seed_avgs": seed_avgs}

        # Data efficiency table
        log(f"\n  === DATA EFFICIENCY (avg over test thetas, {len(SEEDS)} seeds) ===")
        de_methods = ["CL-r4", "LoRA-r4", "Concat+FS", "Full-FT"]
        log(f"  {'Eps':>5}", end="")
        for m in de_methods:
            log(f"  {m:>14}", end="")
        log()
        log(f"  {'-'*65}")

        agg_de = {}
        for n_ep in DATA_EFF_EPS:
            nk = f"n={n_ep}"
            log(f"  {n_ep:>5}", end="")
            agg_de[nk] = {}
            for m in de_methods:
                seed_vals = []
                for sd in seed_data:
                    if nk in sd["data_eff"] and m in sd["data_eff"][nk]:
                        avg = np.mean([sd["data_eff"][nk][m][tk][0]
                                      for tk in test_keys
                                      if tk in sd["data_eff"][nk][m]])
                        seed_vals.append(avg)
                if seed_vals:
                    mu, std = np.mean(seed_vals), np.std(seed_vals)
                    log(f"  {mu:>8.1f}±{std:<5.1f}", end="")
                    agg_de[nk][m] = {"mean": mu, "std": std}
                else:
                    log(f"  {'N/A':>14}", end="")
            log()

        # Zero-shot verification (Walker2d)
        if seed_data[0]["zero_shot_detail"]:
            log(f"\n  === ZERO-SHOT EPISODE LENGTHS ===")
            for m in ["CL-r4-0", "CL-r8-0"]:
                if m not in seed_data[0]["zero_shot_detail"]:
                    continue
                log(f"  {m}:")
                for tv in cfg["test_thetas"]:
                    tk = str(tuple(tv))
                    rets = [sd["zero_shot_detail"][m][tk]["ret"] for sd in seed_data
                            if tk in sd["zero_shot_detail"].get(m, {})]
                    lens = [sd["zero_shot_detail"][m][tk]["ep_len"] for sd in seed_data
                            if tk in sd["zero_shot_detail"].get(m, {})]
                    log(f"    {ts(tv)}: ret={np.mean(rets):.1f}±{np.std(rets):.1f}  "
                        f"ep_len={np.mean(lens):.0f}±{np.std(lens):.0f}")

        all_results[ek] = {"aggregated": agg, "data_efficiency": agg_de,
                           "seed_data": seed_data}

        # Save intermediate
        _save(all_results)
        log(f"\n  [Saved intermediate results]")

    elapsed = time.time() - t0
    log(f"\n{'='*65}")
    log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min, {elapsed/3600:.1f} hr)")
    log(f"{'='*65}")

    _save(all_results)
    log(f"  Saved results/results_final.json")


def _save(all_results):
    """Save results to JSON."""
    def _c(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating, np.float64)): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, tuple): return list(v)
        return str(v)

    jout = {}
    for ek, data in all_results.items():
        jout[ek] = {
            "aggregated": data["aggregated"],
            "data_efficiency": data["data_efficiency"],
            "seeds": []
        }
        for sd in data["seed_data"]:
            sd_out = {
                "standard": {m: {k: {"mean": v[0], "std": v[1]}
                                for k, v in tvals.items()}
                            for m, tvals in sd["standard"].items()},
                "data_eff": {},
                "zero_shot_detail": sd.get("zero_shot_detail", {}),
            }
            for nk, mdata in sd["data_eff"].items():
                sd_out["data_eff"][nk] = {m: {k: {"mean": v[0], "std": v[1]}
                                             for k, v in tvals.items()}
                                         for m, tvals in mdata.items()}
            jout[ek]["seeds"].append(sd_out)

    with open("results/results_final.json", "w") as f:
        json.dump(jout, f, indent=2, default=_c)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"\nFATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
