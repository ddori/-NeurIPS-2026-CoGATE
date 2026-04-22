#!/usr/bin/env python3
"""
Domain Randomization baseline for all 4 environments.

Trains a single PPO policy per environment with domain randomization
across the 11 training configurations (center + single-axis perturbations).
At each episode reset, a random training config is sampled.
Evaluates zero-shot on 13 unseen test configurations.

This is the most natural practical baseline that was missing from the paper.
"""
import os, sys, io, json, warnings, itertools, gc
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

LOG = open("run_log_dr_baseline.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from src.envs import set_multi_physics

D_THETA = 5
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

ENV_PPO_STEPS = {
    "HalfCheetah-v4": 2_000_000,   # 2x normal since learning across many configs
    "Hopper-v4": 2_000_000,
    "Walker2d-v4": 2_000_000,
    "Ant-v4": 4_000_000,           # Ant needs more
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

def ts(tv):
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"


class DomainRandomizationEnv(gym.Wrapper):
    """Wrapper that randomizes physics at each reset."""
    def __init__(self, env_id, train_thetas):
        env = gym.make(env_id)
        super().__init__(env)
        self._env_id = env_id
        self._train_thetas = train_thetas

    def reset(self, **kwargs):
        # Sample a random training configuration
        idx = np.random.randint(len(self._train_thetas))
        theta = self._train_thetas[idx]
        set_multi_physics(self.env, self._env_id, list(zip(PARAM_NAMES, theta)))
        return self.env.reset(**kwargs)


def train_dr_policy(env_id, train_thetas, total_steps):
    """Train a single PPO with domain randomization."""
    path = f"experts/{env_id}_DR_{total_steps//1000}k.zip"
    if os.path.exists(path):
        log(f"  Loading cached DR policy from {path}")
        return PPO.load(path, device="cpu")

    log(f"  Training DR policy ({total_steps//1000}k steps, {len(train_thetas)} configs)...")

    def _mk():
        return DomainRandomizationEnv(env_id, train_thetas)

    venv = make_vec_env(_mk, n_envs=8)
    model = PPO("MlpPolicy", venv, verbose=0, device="cuda",
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=total_steps)
    model.save(path)
    venv.close()
    log(f"  DR policy saved to {path}")
    return PPO.load(path, device="cpu")


def eval_dr(ppo, env_id, theta_vec, n_ep=20):
    """Evaluate DR policy on a specific config (no θ input)."""
    env = gym.make(env_id)
    set_multi_physics(env, env_id, list(zip(PARAM_NAMES, theta_vec)))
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


def load_oracle(env_id, theta_vec):
    """Load pre-trained oracle expert."""
    steps = {"HalfCheetah-v4": 1000, "Hopper-v4": 1000,
             "Walker2d-v4": 1000, "Ant-v4": 2000}
    tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{steps[env_id]}k"
    path = os.path.join("experts", f"{tag}.zip")
    return PPO.load(path, device="cpu")


def main():
    log("=" * 60)
    log("  Domain Randomization Baseline")
    log("=" * 60)

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    log(f"  Train configs: {len(train_thetas)}")
    log(f"  Test configs: {len(test_thetas)}")

    all_results = {}

    for env_id in ["HalfCheetah-v4", "Ant-v4", "Hopper-v4", "Walker2d-v4"]:
        env_name = env_id.replace("-v4", "")
        log(f"\n{'='*60}")
        log(f"  {env_name}")
        log(f"{'='*60}")

        total_steps = ENV_PPO_STEPS[env_id]

        # Train DR policy
        dr_policy = train_dr_policy(env_id, train_thetas, total_steps)

        # Evaluate on test configs
        R = {}
        for tv in test_thetas:
            tk = ts(tv)

            # Oracle
            try:
                oracle = load_oracle(env_id, tv)
                oracle_ret = eval_dr(oracle, env_id, tv)
                R.setdefault("Oracle", {})[tk] = oracle_ret
                del oracle
            except Exception as e:
                log(f"  WARN: Oracle {tk}: {e}")
                continue

            # DR
            dr_ret = eval_dr(dr_policy, env_id, tv)
            R.setdefault("DR", {})[tk] = dr_ret

            pct = dr_ret[0] / oracle_ret[0] * 100 if oracle_ret[0] != 0 else 0
            log(f"  {tk:40s} Oracle={oracle_ret[0]:>8.0f}  DR={dr_ret[0]:>8.0f}  ({pct:.1f}%)")

        # Also eval on training configs
        log(f"\n  Training configs (sanity check):")
        for tv in train_thetas[:3]:  # just a few
            tk = ts(tv)
            dr_ret = eval_dr(dr_policy, env_id, tv)
            try:
                oracle = load_oracle(env_id, tv)
                oracle_ret = eval_dr(oracle, env_id, tv)
                pct = dr_ret[0] / oracle_ret[0] * 100 if oracle_ret[0] != 0 else 0
                log(f"  {tk:40s} Oracle={oracle_ret[0]:>8.0f}  DR={dr_ret[0]:>8.0f}  ({pct:.1f}%)")
                del oracle
            except:
                log(f"  {tk:40s} DR={dr_ret[0]:>8.0f}")

        # Summary
        if "Oracle" in R and "DR" in R:
            oracle_avg = np.mean([v[0] for v in R["Oracle"].values()])
            dr_avg = np.mean([v[0] for v in R["DR"].values()])
            pct = dr_avg / oracle_avg * 100 if oracle_avg != 0 else 0
            log(f"\n  {env_name} Summary: DR avg={dr_avg:.0f} ({pct:.1f}% oracle)")
            all_results[env_name] = {
                "oracle_avg": float(oracle_avg),
                "dr_avg": float(dr_avg),
                "dr_pct": float(pct),
                "per_config": {tk: {"oracle": R["Oracle"][tk], "dr": R["DR"][tk]}
                               for tk in R["DR"] if tk in R["Oracle"]}
            }

        del dr_policy; gc.collect(); torch.cuda.empty_cache()

    # Cross-env summary
    log(f"\n{'='*60}")
    log(f"  Cross-Environment Summary")
    log(f"{'='*60}")
    log(f"  {'Environment':<15} {'DR %Oracle':>12} {'CoGATE %Oracle':>16} {'Concat %Oracle':>16}")
    log(f"  {'-'*60}")
    # Known CoGATE/Concat results for comparison
    known = {
        "HalfCheetah": (70.4, 38.8),
        "Ant": (89.9, 67.1),
        "Hopper": (66.9, 65.7),
        "Walker2d": (71.7, 63.4),
    }
    for env_name, r in all_results.items():
        cg, cc = known.get(env_name, (0, 0))
        log(f"  {env_name:<15} {r['dr_pct']:>11.1f}% {cg:>15.1f}% {cc:>15.1f}%")

    with open("results/results_dr.json", "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    log(f"\nSaved to results/results_dr.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        import traceback; log(traceback.format_exc())
    finally:
        LOG.close()
