#!/usr/bin/env python3
"""Measure E_{s,theta}[||Delta pi*||^2] on HalfCheetah-5D for App B non-vacuity.

The Prop.1 bound reads 2 * eps_mult * E[||Delta pi*||^2] + 2 * eps_rank.
Only the ratio eps_mult has been reported so far; this script grounds the
denominator with a concrete scalar so the bound is readable as a number
rather than 'small fraction of an unknown quantity'."""
import os, json, itertools
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from src.envs import set_multi_physics

PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}


def make_test_thetas():
    thetas = []
    for i, j in itertools.combinations(range(5), 2):
        vi = [v for v in AXIS_VALUES[PARAM_NAMES[i]] if v != CENTER[i]]
        vj = [v for v in AXIS_VALUES[PARAM_NAMES[j]] if v != CENTER[j]]
        t = CENTER[:]; t[i] = vi[0]; t[j] = vj[-1]; thetas.append(t)
    t = CENTER[:]; t[0]=-6.0; t[1]=1.3; t[2]=0.5; thetas.append(t)
    t = CENTER[:]; t[0]=-14.0; t[3]=2.0; t[4]=0.5; thetas.append(t)
    t = CENTER[:]; t[1]=0.75; t[2]=2.0; t[3]=0.5; thetas.append(t)
    return thetas


def load_expert(env_id, tv, steps=1_000_000):
    tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in tv)}_{steps//1000}k"
    return PPO.load(os.path.join("experts", f"{tag}.zip"), device="cpu")


def collect_obs(env_id, n=500):
    env = gym.make(env_id)
    set_multi_physics(env, env_id, list(zip(PARAM_NAMES, CENTER)))
    out = []
    for _ in range(50):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            out.append(o.copy()); o = o2
            if d or tr: break
            if len(out) >= n: break
        if len(out) >= n: break
    env.close()
    return np.array(out[:n])


def actions(ppo, obs):
    return np.array([ppo.predict(o, deterministic=True)[0] for o in obs])


ENV_CENTER_STEPS = {
    "HalfCheetah-v4": 1_000_000, "Hopper-v4": 1_000_000,
    "Walker2d-v4": 1_000_000, "Ant-v4": 2_000_000,
}


def main():
    results = {}
    for env_id, ckpt_steps in ENV_CENTER_STEPS.items():
        print(f"\n==== {env_id} (experts={ckpt_steps//1000}k) ====")
        try:
            obs = collect_obs(env_id)
            a_center = actions(load_expert(env_id, CENTER, steps=ckpt_steps), obs)
        except Exception as e:
            print(f"  could not load center expert: {e}")
            continue
        tests = make_test_thetas()
        per_cfg = {}
        for tv in tests:
            try:
                a = actions(load_expert(env_id, tv, steps=ckpt_steps), obs)
                d = a - a_center
                sq = float((d ** 2).sum(axis=1).mean())
                per_cfg[str(tv)] = sq
            except Exception as e:
                print(f"  skip {tv}: {str(e)[:60]}")
        if not per_cfg:
            continue
        e_sq = float(np.mean(list(per_cfg.values())))
        print(f"  E_s,theta[||Delta pi*||^2] = {e_sq:.4f} over {len(per_cfg)} configs")
        results[env_id] = {
            "n_configs": len(per_cfg), "n_states": len(obs),
            "per_config": per_cfg, "E_norm_sq": e_sq,
        }
    with open("results/delta_pi_norm.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved -> results/delta_pi_norm.json")


if __name__ == "__main__":
    main()
