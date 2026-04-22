#!/usr/bin/env python3
"""
Compute ε_mult (CP decomposition residual) for the paper.
ε_mult measures how well policy perturbations decompose as a rank-r CP tensor.

For each environment, we:
1. Collect observations from center env
2. Get oracle actions for all train+test configs
3. Compute Δa = a(θ) - a(center)
4. For test configs: fit rank-r CP decomposition
   Δa(s,θ) ≈ Σ_k f_k(s) · Π_i h_{i,k}(θ_i)
5. ε_mult = ||residual||² / ||Δa||²
"""
import os, sys, io, json, warnings, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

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
    "HalfCheetah-v4": 1_000_000, "Hopper-v4": 1_000_000,
    "Walker2d-v4": 1_000_000, "Ant-v4": 2_000_000,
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

def load_expert(env_id, theta_vec):
    ppo_steps = ENV_PPO_STEPS[env_id]
    tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_{ppo_steps//1000}k"
    return PPO.load(os.path.join("experts", f"{tag}.zip"), device="cpu")

def collect_observations(env_id, n_obs=500):
    env = gym.make(env_id)
    set_multi_physics(env, env_id, list(zip(PARAM_NAMES, CENTER)))
    obs_list = []
    for _ in range(50):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            obs_list.append(o.copy()); o = o2
            if d or tr: break
            if len(obs_list) >= n_obs: break
        if len(obs_list) >= n_obs: break
    env.close()
    return np.array(obs_list[:n_obs])

def get_actions(ppo, obs):
    actions = []
    for o in obs:
        a, _ = ppo.predict(o, deterministic=True)
        actions.append(a)
    return np.array(actions)


def compute_eps_mult(DA_all, theta_vecs, obs, rank=4, n_iters=2000):
    """
    Compute ε_mult via gradient-based CP decomposition.

    DA_all: dict mapping theta_tuple -> Δa array (n_obs, act_dim)
    theta_vecs: list of theta vectors to use
    rank: CP rank

    Fits: Δa(s, θ) ≈ Σ_k f_k(s) · Π_i h_{i,k}(θ_i)
    where f_k(s) is learned per-obs, h_{i,k} is learned per-axis-value.
    """
    # Build data tensor: (n_configs, n_obs, act_dim)
    configs = [tuple(tv) for tv in theta_vecs if tuple(tv) in DA_all]
    n_cfg = len(configs)
    n_obs = len(obs)
    act_dim = DA_all[configs[0]].shape[1]

    # Stack into tensor
    Y = np.stack([DA_all[c] for c in configs])  # (n_cfg, n_obs, act_dim)
    Y_t = torch.FloatTensor(Y)

    total_var = (Y_t ** 2).sum().item()
    if total_var < 1e-10:
        return 0.0

    # Normalize theta values per axis
    theta_mat = np.array([list(c) for c in configs])  # (n_cfg, d)
    theta_norm = (theta_mat - theta_mat.mean(0)) / (theta_mat.std(0) + 1e-8)
    theta_t = torch.FloatTensor(theta_norm)  # (n_cfg, d)

    # Learnable parameters
    # f_k: (n_obs, act_dim, rank) - per-observation basis functions
    # w_ik, b_ik: per-axis gates (d, rank)
    f = nn.Parameter(torch.randn(n_obs, act_dim, rank) * 0.01)
    w = nn.Parameter(torch.randn(D_THETA, rank) * 0.1)
    b = nn.Parameter(torch.zeros(D_THETA, rank))

    optimizer = optim.Adam([f, w, b], lr=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iters)

    best_loss = float('inf')
    for it in range(n_iters):
        # h_{i,k}(θ_i) = sigmoid(w_ik * θ_i + b_ik)
        # For each config c: gate_k(θ_c) = Π_i h_{i,k}(θ_{c,i})
        # theta_t: (n_cfg, d), w: (d, rank), b: (d, rank)
        # h: (n_cfg, d, rank)
        h = torch.sigmoid(theta_t.unsqueeze(2) * w.unsqueeze(0) + b.unsqueeze(0))
        # gate: (n_cfg, rank) = product over d
        gate = h.prod(dim=1)  # (n_cfg, rank)

        # pred: (n_cfg, n_obs, act_dim) = Σ_k f_k(s) * gate_k(θ)
        # f: (n_obs, act_dim, rank), gate: (n_cfg, rank)
        # pred[c, s, a] = Σ_k f[s, a, k] * gate[c, k]
        pred = torch.einsum('sar,cr->csa', f, gate)

        loss = ((pred - Y_t) ** 2).sum() / total_var

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()

    return best_loss


def main():
    results = {}

    for env_id in ["HalfCheetah-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4"]:
        print(f"\n{'='*60}")
        print(f"  {env_id}")
        print(f"{'='*60}")

        train_thetas = make_train_thetas()
        test_thetas = make_test_thetas()
        all_thetas = train_thetas + test_thetas

        obs = collect_observations(env_id)
        print(f"  Observations: {len(obs)}")

        # Get oracle actions
        A = {}
        for tv in all_thetas:
            key = tuple(tv)
            if key in A: continue
            try:
                ppo = load_expert(env_id, tv)
                A[key] = get_actions(ppo, obs)
                del ppo
            except Exception as e:
                print(f"  WARN: {ts(tv)}: {e}")

        center_key = tuple(CENTER)
        a_center = A[center_key]
        DA = {k: a - a_center for k, a in A.items() if k != center_key}

        # Compute ε_sep (additive)
        # Build single-axis effects
        single_axis = {}
        for tv in train_thetas:
            changed = [(i, v) for i, (v, c) in enumerate(zip(tv, CENTER)) if abs(v - c) > 1e-6]
            if len(changed) == 1:
                single_axis[(changed[0][0], changed[0][1])] = DA[tuple(tv)]

        # ε_sep on test configs
        eps_sep_vals = []
        for tv in test_thetas:
            key = tuple(tv)
            if key not in DA: continue
            da_actual = DA[key]
            # Additive prediction
            da_pred = np.zeros_like(da_actual)
            for i, (v, c) in enumerate(zip(tv, CENTER)):
                if abs(v - c) > 1e-6:
                    sa_key = (i, v)
                    if sa_key in single_axis:
                        da_pred += single_axis[sa_key]
            resid = np.sum((da_actual - da_pred) ** 2)
            total = np.sum(da_actual ** 2)
            eps = resid / max(total, 1e-10)
            eps_sep_vals.append(eps)

        eps_sep_mean = np.mean(eps_sep_vals)
        print(f"  ε_sep = {eps_sep_mean:.3f}")

        # Compute ε_mult at different ranks
        env_results = {"eps_sep": float(eps_sep_mean)}
        for rank in [4, 8]:
            eps_mult = compute_eps_mult(DA, test_thetas, obs, rank=rank, n_iters=3000)
            env_results[f"eps_mult_r{rank}"] = float(eps_mult)
            print(f"  ε_mult (r={rank}) = {eps_mult:.4f}")

        results[env_id] = env_results

    with open("results/eps_mult.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to results/eps_mult.json")


if __name__ == "__main__":
    main()
