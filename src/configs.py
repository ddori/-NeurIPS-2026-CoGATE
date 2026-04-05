"""Environment configurations for TIC experiments."""
import os
from collections import OrderedDict

# Use reduced PPO steps for faster iteration on CPU; set FULL_PPO=1 for final run
_FAST = not bool(os.environ.get("FULL_PPO", ""))

ENV_CONFIGS = OrderedDict({
    "Hopper-Gravity": dict(
        env_id="Hopper-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-4.0, -7.0, -14.0, -20.0],
        test_thetas=[-3.0, -5.0, -12.0, -18.0],
        cat="mujoco", ppo_steps=500_000 if _FAST else 1_000_000, n_envs=8, grav_idx=2,
        tic_expected=True, desc="Hopper gravity (TIC)", min_good_return=200 if not _FAST else 50,
    ),
    "HalfCheetah-Gravity": dict(
        env_id="HalfCheetah-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-4.0, -7.0, -14.0, -20.0],
        test_thetas=[-3.0, -5.0, -12.0, -18.0],
        cat="mujoco", ppo_steps=500_000 if _FAST else 1_000_000, n_envs=8, grav_idx=2,
        tic_expected=True, desc="HalfCheetah gravity (TIC)", min_good_return=200 if not _FAST else 50,
    ),
    "Walker2d-Gravity": dict(
        env_id="Walker2d-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-6.0, -8.0, -12.0, -15.0],
        test_thetas=[-5.0, -7.0, -13.0, -14.0],
        cat="mujoco", ppo_steps=500_000 if _FAST else 2_000_000, n_envs=8, grav_idx=2,
        tic_expected=True, desc="Walker2d gravity (TIC)", min_good_return=200 if not _FAST else 50,
    ),
    "Pendulum-Gravity": dict(
        env_id="Pendulum-v1", param_name="gravity",
        src=9.81,
        train_thetas=[5.0, 7.0, 12.0, 15.0],
        test_thetas=[3.0, 6.0, 8.0, 14.0],
        cat="classic", ppo_steps=200_000 if _FAST else 1_000_000, n_envs=8,
        tic_expected=True, desc="Pendulum gravity (TIC)", min_good_return=-400,
    ),
    "Pendulum-Length": dict(
        env_id="Pendulum-v1", param_name="length",
        src=1.0,
        train_thetas=[0.5, 0.75, 1.5, 2.5],
        test_thetas=[0.3, 0.6, 2.0, 3.0],
        cat="classic", ppo_steps=200_000 if _FAST else 500_000, n_envs=8,
        tic_expected=False, desc="Pendulum length (Non-TIC)", min_good_return=-600,
    ),
    "HalfCheetah-Mass": dict(
        env_id="HalfCheetah-v4", param_name="mass_scale",
        src=1.0,
        train_thetas=[0.5, 0.75, 1.5, 2.0],
        test_thetas=[0.6, 0.85, 1.25, 1.75],
        cat="mujoco", ppo_steps=500_000 if _FAST else 1_000_000, n_envs=8,
        tic_expected=False, desc="HalfCheetah mass (Non-TIC)", min_good_return=200 if not _FAST else 50,
    ),
})
