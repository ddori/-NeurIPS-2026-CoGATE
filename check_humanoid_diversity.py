#!/usr/bin/env python3
"""
Quick policy diversity check for Humanoid-v4.
Train a few PPO experts at extreme physics settings and measure pairwise action distance.
"""
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.envs import set_multi_physics
import os, gc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")
ENV_ID = "Humanoid-v4"
PPO_STEPS = 3_000_000  # Humanoid needs more training
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]

# Test a subset: center + extreme values on gravity, mass, friction
CONFIGS = [
    ("center", CENTER[:]),
    ("gra=-6", [-6.0, 1.0, 1.0, 1.0, 1.0]),
    ("gra=-14", [-14.0, 1.0, 1.0, 1.0, 1.0]),
    ("mas=0.75", [-9.81, 0.75, 1.0, 1.0, 1.0]),
    ("mas=1.3", [-9.81, 1.3, 1.0, 1.0, 1.0]),
    ("fri=0.5", [-9.81, 1.0, 0.5, 1.0, 1.0]),
    ("fri=2.0", [-9.81, 1.0, 2.0, 1.0, 1.0]),
]

def expert_path(theta_vec):
    tag = f"{ENV_ID}_div_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{PPO_STEPS//1000}k"
    return os.path.join("experts", f"{tag}.zip")

def train_or_load(name, theta_vec):
    path = expert_path(theta_vec)
    if os.path.exists(path):
        print(f"  Loading cached: {name}")
        return PPO.load(path, device=PPO_DEVICE)

    print(f"  Training: {name} ({PPO_STEPS//1000}k steps)...")
    tv = theta_vec
    def _mk():
        e = gym.make(ENV_ID)
        set_multi_physics(e, ENV_ID, list(zip(PARAM_NAMES, tv)))
        return e
    venv = make_vec_env(_mk, n_envs=8)
    model = PPO("MlpPolicy", venv, verbose=0, device=DEVICE,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=PPO_STEPS)
    os.makedirs("experts", exist_ok=True)
    model.save(path)
    venv.close()

    # Eval
    env = gym.make(ENV_ID)
    set_multi_physics(env, ENV_ID, list(zip(PARAM_NAMES, tv)))
    rets = []
    for _ in range(10):
        o, _ = env.reset(); ret = 0
        for _ in range(1000):
            a, _ = model.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    print(f"    Return: {np.mean(rets):.0f} ± {np.std(rets):.0f}")

    return PPO.load(path, device=PPO_DEVICE)

def collect_actions(ppo, theta_vec, ref_obs):
    """Get deterministic actions for reference observations."""
    actions = []
    for obs in ref_obs:
        a, _ = ppo.predict(obs, deterministic=True)
        actions.append(a)
    return np.array(actions)

def main():
    print("=" * 60)
    print("  Humanoid-v4 Policy Diversity Check")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # Train/load experts
    print("\n[1] Training/loading experts")
    experts = {}
    for name, tv in CONFIGS:
        experts[name] = train_or_load(name, tv)
        gc.collect()

    # Collect reference observations from center env
    print("\n[2] Collecting reference observations")
    env = gym.make(ENV_ID)
    ref_obs = []
    for _ in range(5):  # 5 episodes
        o, _ = env.reset()
        for _ in range(200):  # 200 steps each
            ref_obs.append(o.copy())
            a, _ = experts["center"].predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a)
            if d or tr: break
    env.close()
    ref_obs = np.array(ref_obs[:500])  # Use 500 obs
    print(f"  Reference obs: {len(ref_obs)}")

    # Compute actions for each expert
    print("\n[3] Computing policy outputs")
    policy_actions = {}
    for name, tv in CONFIGS:
        policy_actions[name] = collect_actions(experts[name], tv, ref_obs)
        print(f"  {name}: action mean={np.mean(np.abs(policy_actions[name])):.4f}")

    # Compute pairwise L2 distances
    print("\n[4] Pairwise L2 distances")
    names = [name for name, _ in CONFIGS]
    dists = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            d = np.mean(np.sqrt(np.sum((policy_actions[names[i]] - policy_actions[names[j]])**2, axis=1)))
            dists.append(d)
            print(f"  {names[i]:>10} vs {names[j]:<10}: {d:.4f}")

    avg_div = np.mean(dists)
    print(f"\n  Average policy diversity: {avg_div:.4f}")

    # Compare with known values
    print("\n[5] Comparison with known environments")
    print(f"  HalfCheetah: 1.547 (balance-free, CoGATE wins)")
    print(f"  Ant:         0.878 (balance-free, CoGATE wins)")
    print(f"  Walker2d:    0.827 (balance-dominated, Concat wins)")
    print(f"  Hopper:      0.259 (balance-dominated, Concat wins)")
    print(f"  Humanoid:    {avg_div:.3f} {'← HIGH (likely CoGATE advantage)' if avg_div > 0.8 else '← LOW (likely Concat competitive)' if avg_div < 0.5 else '← MEDIUM (uncertain)'}")

if __name__ == "__main__":
    main()
