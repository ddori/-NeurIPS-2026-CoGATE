#!/usr/bin/env python3
"""
Separability analysis: measure how well oracle policy *behavior* changes
decompose into independent per-parameter effects.

Key insight: raw weight comparison is meaningless (PPO trains independently,
weight symmetries exist). Instead, we compare policy OUTPUTS.

For each environment:
1. Collect a common set of observations from the center environment
2. For each oracle π*(θ), compute actions: a(θ, s) for all s
3. Compute Δa(θ, s) = a(θ, s) - a(center, s)
4. Single-axis effect: f_i(v, s) = Δa when only axis i = v
5. For multi-axis test configs: Δa_pred(s) = Σ_i f_i(θ_i, s)
6. Measure R² between Δa_pred and Δa_actual

High R² = behavior is separable → factored gate can predict it
Low R² = strong interactions → factored gate will struggle
"""
import os, sys, io, json, warnings, itertools
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

import gymnasium as gym
from stable_baselines3 import PPO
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
    "HalfCheetah-v4": 1_000_000,
    "Hopper-v4": 1_000_000,
    "Walker2d-v4": 1_000_000,
    "Ant-v4": 2_000_000,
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

def n_axes_changed(tv):
    return sum(1 for v, c in zip(tv, CENTER) if abs(v - c) > 1e-6)

def load_expert(env_id, theta_vec, ppo_steps):
    tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{ppo_steps//1000}k"
    path = os.path.join("experts", f"{tag}.zip")
    return PPO.load(path, device="cpu")

def collect_observations(env_id, n_obs=2000):
    """Collect diverse observations from center environment."""
    env = gym.make(env_id)
    set_multi_physics(env, env_id, list(zip(PARAM_NAMES, CENTER)))
    obs_list = []
    for _ in range(20):  # multiple episodes
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            obs_list.append(o.copy())
            o = o2
            if d or tr:
                break
            if len(obs_list) >= n_obs:
                break
        if len(obs_list) >= n_obs:
            break
    env.close()
    return np.array(obs_list[:n_obs])

def get_actions(ppo, obs_array):
    """Get deterministic actions for a batch of observations."""
    actions = []
    for o in obs_array:
        a, _ = ppo.predict(o, deterministic=True)
        actions.append(a)
    return np.array(actions)

def analyze_env(env_id):
    ppo_steps = ENV_PPO_STEPS[env_id]
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()

    print(f"\n{'='*60}")
    print(f"  {env_id} — Behavioral Separability Analysis")
    print(f"{'='*60}")

    # Collect common observation set
    print(f"  Collecting observations...", end=" ", flush=True)
    obs = collect_observations(env_id)
    print(f"{len(obs)} observations")

    # Get actions from all oracles
    A = {}
    for tv in train_thetas + test_thetas:
        key = tuple(tv)
        if key in A:
            continue
        try:
            ppo = load_expert(env_id, tv, ppo_steps)
            A[key] = get_actions(ppo, obs)
            del ppo
        except Exception as e:
            print(f"  WARN: Failed to load {ts(tv)}: {e}")

    center_key = tuple(CENTER)
    a_center = A[center_key]
    print(f"  Action dim: {a_center.shape[1]}, obs: {len(obs)}")

    # Compute Δa for all configs
    DA = {k: a - a_center for k, a in A.items() if k != center_key}

    # Build single-axis effects
    single_axis_effects = {}
    for tv in train_thetas:
        changed = [(i, v) for i, (v, c) in enumerate(zip(tv, CENTER)) if abs(v - c) > 1e-6]
        if len(changed) == 1:
            ax_i, ax_v = changed[0]
            single_axis_effects[(ax_i, ax_v)] = DA[tuple(tv)]

    print(f"  Single-axis effects: {len(single_axis_effects)}")

    # Policy diversity: avg L2 distance of actions across configs (normalized)
    all_actions = list(A.values())
    action_dists = []
    for i in range(len(all_actions)):
        for j in range(i+1, len(all_actions)):
            d = np.mean(np.sqrt(np.sum((all_actions[i] - all_actions[j])**2, axis=1)))
            action_dists.append(d)
    policy_diversity = float(np.mean(action_dists))

    # Norm of action changes (how much does physics affect actions?)
    da_norms = {ts(tv): float(np.mean(np.sqrt(np.sum(da**2, axis=1))))
                for tv, da in zip(train_thetas + test_thetas,
                                  [DA.get(tuple(tv), np.zeros_like(a_center)) for tv in train_thetas + test_thetas])
                if tuple(tv) != center_key and tuple(tv) in DA}

    # Analyze test configs
    results = {}
    all_actual_flat = []
    all_predicted_flat = []

    for tv in test_thetas:
        key = tuple(tv)
        if key not in DA:
            continue
        actual = DA[key]  # [n_obs, action_dim]
        predicted = np.zeros_like(actual)
        changed = [(i, v) for i, (v, c) in enumerate(zip(tv, CENTER)) if abs(v - c) > 1e-6]
        ok = True
        for ax_i, ax_v in changed:
            if (ax_i, ax_v) in single_axis_effects:
                predicted += single_axis_effects[(ax_i, ax_v)]
            else:
                ok = False; break
        if not ok:
            continue

        # R² per config (across all obs×action_dim)
        actual_flat = actual.flatten()
        predicted_flat = predicted.flatten()
        ss_res = np.sum((actual_flat - predicted_flat)**2)
        ss_tot = np.sum((actual_flat - actual_flat.mean())**2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)

        # Also compute R² relative to zero baseline (ΔW=0)
        ss_tot_zero = np.sum(actual_flat**2)
        r2_vs_zero = 1 - ss_res / (ss_tot_zero + 1e-10)

        # Cosine similarity of flattened vectors
        cos_sim = float(np.dot(actual_flat, predicted_flat) /
                       (np.linalg.norm(actual_flat) * np.linalg.norm(predicted_flat) + 1e-10))

        # Per-observation action prediction accuracy
        per_obs_r2 = []
        for obs_idx in range(len(obs)):
            a_act = actual[obs_idx]
            a_pred = predicted[obs_idx]
            ss_r = np.sum((a_act - a_pred)**2)
            ss_t = np.sum((a_act - a_act.mean())**2)
            if ss_t > 1e-10:
                per_obs_r2.append(1 - ss_r / ss_t)
        mean_per_obs_r2 = float(np.mean(per_obs_r2)) if per_obs_r2 else 0.0

        n_ax = n_axes_changed(tv)
        tk = ts(tv)
        results[tk] = dict(r2=float(r2), r2_vs_zero=float(r2_vs_zero),
                           cos_sim=cos_sim, n_axes=n_ax,
                           mean_per_obs_r2=mean_per_obs_r2)
        all_actual_flat.append(actual_flat)
        all_predicted_flat.append(predicted_flat)

        print(f"  {tk:40s} R²={r2:.3f}  cos={cos_sim:.3f}  ({n_ax}-axis)")

    if not all_actual_flat:
        return None

    # Global R²
    all_actual_flat = np.concatenate(all_actual_flat)
    all_predicted_flat = np.concatenate(all_predicted_flat)
    global_ss_res = np.sum((all_actual_flat - all_predicted_flat)**2)
    global_ss_tot = np.sum((all_actual_flat - all_actual_flat.mean())**2)
    global_r2 = 1 - global_ss_res / (global_ss_tot + 1e-10)

    # By axis count
    for n_ax in [2, 3]:
        configs = {k: v for k, v in results.items() if v['n_axes'] == n_ax}
        if configs:
            avg_r2 = np.mean([v['r2'] for v in configs.values()])
            avg_cos = np.mean([v['cos_sim'] for v in configs.values()])
            print(f"\n  {n_ax}-axis avg: R²={avg_r2:.3f}  cos={avg_cos:.3f}")

    print(f"\n  Summary:")
    print(f"    Global behavioral separability R² = {global_r2:.4f}")
    print(f"    Policy diversity (avg action L2) = {policy_diversity:.4f}")

    return dict(
        env_id=env_id,
        global_r2=float(global_r2),
        policy_diversity=float(policy_diversity),
        per_config={k: {kk: float(vv) if isinstance(vv, (float, np.floating)) else vv
                        for kk, vv in v.items()} for k, v in results.items()},
    )


def main():
    print("=" * 60)
    print("  Oracle Policy Behavioral Separability Analysis")
    print("=" * 60)

    all_results = {}
    for env_id in ["HalfCheetah-v4", "Ant-v4", "Hopper-v4", "Walker2d-v4"]:
        r = analyze_env(env_id)
        if r:
            all_results[env_id] = r

    # Cross-environment summary
    print(f"\n{'='*60}")
    print(f"  Cross-Environment Summary")
    print(f"{'='*60}")
    print(f"  {'Environment':<20s} {'Sep. R²':>8s} {'Pol.Div.':>9s}  CoGATE wins?")
    print(f"  {'-'*55}")
    for env_id, r in all_results.items():
        name = env_id.replace("-v4", "")
        wins = "Yes" if name in ["HalfCheetah", "Ant"] else "Competitive"
        print(f"  {name:<20s} {r['global_r2']:>8.3f} {r['policy_diversity']:>9.4f}  {wins}")

    with open("results/separability_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to results/separability_analysis.json")


if __name__ == "__main__":
    main()
