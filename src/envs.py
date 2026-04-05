"""Environment helpers: make, set physics, collect demos."""
import math, os
import numpy as np
import gymnasium as gym

_orig_body_cache = {}

def set_physics(env, cfg, val):
    uw = env.unwrapped
    p = cfg["param_name"]
    if cfg["cat"] == "classic":
        if p == "gravity": uw.g = val
        elif p == "length": uw.l = val
        elif p == "mass": uw.m = val
        return
    if p == "gravity":
        uw.model.opt.gravity[cfg.get("grav_idx", 2)] = val
    elif p == "mass_scale":
        eid = cfg["env_id"]
        if eid not in _orig_body_cache:
            ref = gym.make(eid)
            _orig_body_cache[eid] = {
                "mass": ref.unwrapped.model.body_mass.copy(),
                "inertia": ref.unwrapped.model.body_inertia.copy(),
            }
            ref.close()
        uw.model.body_mass[:] = _orig_body_cache[eid]["mass"] * val
        uw.model.body_inertia[:] = _orig_body_cache[eid]["inertia"] * val

def make_env(cfg, val=None):
    env = gym.make(cfg["env_id"])
    if val is not None: set_physics(env, cfg, val)
    return env

def env_dims(cfg):
    env = make_env(cfg)
    od = env.observation_space.shape[0]
    ad = env.action_space.shape[0]
    lo = env.action_space.low.copy()
    hi = env.action_space.high.copy()
    env.close()
    return od, ad, lo, hi

def set_state(env, state, cfg):
    uw = env.unwrapped
    try:
        if cfg["cat"] == "classic" and "Pendulum" in cfg["env_id"]:
            th = math.atan2(float(state[1]), float(state[0]))
            uw.state = np.array([th, float(state[2])])
        elif cfg["cat"] == "mujoco":
            nq, nv = uw.model.nq, uw.model.nv
            qp = uw.data.qpos.copy(); qv = uw.data.qvel.copy()
            if len(state) >= nq - 1 + nv:
                qp[1:nq] = state[:nq-1]
                qv[:nv] = state[nq-1:nq-1+nv]
            uw.set_state(qp, qv)
    except: pass

def train_expert(cfg, theta_val, device, experts_dir="experts", force=False):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    tag = f"{cfg['env_id']}_{cfg['param_name']}_{theta_val:.4f}_{cfg['ppo_steps']//1000}k"
    path = os.path.join(experts_dir, f"{tag}.zip")
    if os.path.exists(path) and not force:
        return PPO.load(path, device=device)

    def _mk():
        e = gym.make(cfg["env_id"])
        set_physics(e, cfg, theta_val)
        return e
    venv = make_vec_env(_mk, n_envs=cfg.get("n_envs", 8))
    if cfg["cat"] == "classic":
        model = PPO("MlpPolicy", venv, verbose=0, device=device,
                    learning_rate=1e-3, n_steps=1024, batch_size=64,
                    n_epochs=10, gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0)
    else:
        model = PPO("MlpPolicy", venv, verbose=0, device=device,
                    learning_rate=3e-4, n_steps=2048, batch_size=256,
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=cfg["ppo_steps"])
    model.save(path)
    venv.close()
    return model

def eval_ppo(ppo, cfg, val, n_ep=30, max_steps=1000):
    env = make_env(cfg, val)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def collect_demos(ppo, cfg, val, n_ep=50, max_steps=1000):
    env = make_env(cfg, val)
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
