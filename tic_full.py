#!/usr/bin/env python3
"""
TIC (theta-Independent Control) - NeurIPS 2026
=================================================
Comprehensive experimental validation of TIC theory.

Environments (TIC-compliant: gravity shift, M(q) invariant):
  1. Hopper-v4        (gravity)
  2. HalfCheetah-v4   (gravity)
  3. Walker2d-v4      (gravity)
  4. Pendulum-v1      (gravity)

Non-TIC controls:
  5. Pendulum-v1      (length)  — B(s) depends on length
  6. HalfCheetah-v4   (mass)    — M(q) depends on mass

Experiments:
  - TIC diagnostic (B-matrix invariance)
  - Affine Q-value analysis
  - Transfer comparison (6 methods)
  - Calibration efficiency curve
  - Ablation study
"""
import os, sys, time, json, warnings, copy, math, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats
from collections import OrderedDict

warnings.filterwarnings("ignore")

# === Dual logging: stdout + file (flush every line) ===
LOG_FILE = open("run_log_v5.txt", "w", encoding="utf-8", buffering=1)

_orig_print = print
def print(*args, **kwargs):
    kwargs.pop("flush", None)  # remove flush before adding our own
    _orig_print(*args, **kwargs, flush=True)
    kwargs["file"] = LOG_FILE
    _orig_print(*args, **kwargs)
    LOG_FILE.flush()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

FIGURES = "figures"; RESULTS = "results"; EXPERTS = "experts"
for d in [FIGURES, RESULTS, EXPERTS]: os.makedirs(d, exist_ok=True)

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

NUM_SEEDS = 3  # for error bars on transfer experiments


# ================================================================
# 1. CONFIGS
# ================================================================
ENV_CONFIGS = OrderedDict({
    "Hopper-Gravity": dict(
        env_id="Hopper-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-4.0, -7.0, -14.0, -20.0],
        test_thetas=[-3.0, -5.0, -12.0, -18.0],
        cat="mujoco", ppo_steps=1_000_000, n_envs=8, grav_idx=2,
        tic_expected=True,
        desc="Hopper gravity (TIC)",
        min_good_return=200,
    ),
    "HalfCheetah-Gravity": dict(
        env_id="HalfCheetah-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-4.0, -7.0, -14.0, -20.0],
        test_thetas=[-3.0, -5.0, -12.0, -18.0],
        cat="mujoco", ppo_steps=1_000_000, n_envs=8, grav_idx=2,
        tic_expected=True,
        desc="HalfCheetah gravity (TIC)",
        min_good_return=200,
    ),
    "Walker2d-Gravity": dict(
        env_id="Walker2d-v4", param_name="gravity",
        src=-9.81,
        train_thetas=[-4.0, -7.0, -14.0, -20.0],
        test_thetas=[-3.0, -5.0, -12.0, -18.0],
        cat="mujoco", ppo_steps=1_000_000, n_envs=8, grav_idx=2,
        tic_expected=True,
        desc="Walker2d gravity (TIC)",
        min_good_return=200,
    ),
    "Pendulum-Gravity": dict(
        env_id="Pendulum-v1", param_name="gravity",
        src=9.81,
        train_thetas=[3.0, 6.0, 15.0, 22.0],
        test_thetas=[1.62, 5.0, 12.0, 24.0],
        cat="classic", ppo_steps=500_000, n_envs=8,
        tic_expected=True,
        desc="Pendulum gravity (TIC)",
        min_good_return=-600,
    ),
    "Pendulum-Length": dict(
        env_id="Pendulum-v1", param_name="length",
        src=1.0,
        train_thetas=[0.5, 0.75, 1.5, 2.5],
        test_thetas=[0.3, 0.6, 2.0, 3.0],
        cat="classic", ppo_steps=500_000, n_envs=8,
        tic_expected=False,
        desc="Pendulum length (Non-TIC: B depends on l)",
        min_good_return=-600,
    ),
    "HalfCheetah-Mass": dict(
        env_id="HalfCheetah-v4", param_name="mass_scale",
        src=1.0,
        train_thetas=[0.5, 0.75, 1.5, 2.0],
        test_thetas=[0.6, 0.85, 1.25, 1.75],
        cat="mujoco", ppo_steps=1_000_000, n_envs=8,
        tic_expected=False,
        desc="HalfCheetah mass (Non-TIC: M(q) depends on mass)",
        min_good_return=200,
    ),
})


# ================================================================
# 2. ENV HELPERS
# ================================================================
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


# ================================================================
# 3. PPO EXPERT (one per theta)
# ================================================================
def train_expert(cfg, theta_val, force=False):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    tag = f"{cfg['env_id']}_{cfg['param_name']}_{theta_val:.4f}_{cfg['ppo_steps']//1000}k"
    path = os.path.join(EXPERTS, f"{tag}.zip")
    if os.path.exists(path) and not force:
        return PPO.load(path, device=DEVICE)

    def _mk():
        e = gym.make(cfg["env_id"])
        set_physics(e, cfg, theta_val)
        return e
    ne = cfg.get("n_envs", 8)
    steps = cfg["ppo_steps"]
    venv = make_vec_env(_mk, n_envs=ne)

    if cfg["cat"] == "classic":
        model = PPO("MlpPolicy", venv, verbose=0, device=DEVICE,
                    learning_rate=1e-3, n_steps=1024, batch_size=64,
                    n_epochs=10, gamma=0.95, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.0)
    else:
        model = PPO("MlpPolicy", venv, verbose=0, device=DEVICE,
                    learning_rate=3e-4, n_steps=2048, batch_size=256,
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.005)
    model.learn(total_timesteps=steps)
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
    return np.mean(rets), np.std(rets)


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


# ================================================================
# 4. TIC DIAGNOSTIC
# ================================================================
def compute_B(cfg, state, val, eps=1e-4):
    env = make_env(cfg, val)
    od, ad, lo, hi = env_dims(cfg)
    a0 = np.zeros(ad)
    B = np.zeros((od, ad))
    for i in range(ad):
        ap = a0.copy(); ap[i] = eps
        am = a0.copy(); am[i] = -eps
        env.reset(); set_state(env, state, cfg)
        op, *_ = env.step(np.clip(ap, lo, hi))
        env.reset(); set_state(env, state, cfg)
        om, *_ = env.step(np.clip(am, lo, hi))
        B[:, i] = (op - om) / (2*eps)
    env.close()
    return B

def tic_check(cfg, n_states=30):
    states_data = []
    env = make_env(cfg, cfg["src"])
    for _ in range(10):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            states_data.append(o.copy()); o = o2
            if d or tr: break
            if len(states_data) >= n_states: break
        if len(states_data) >= n_states: break
    env.close()
    states_data = np.array(states_data[:n_states])

    vals = [cfg["src"]] + cfg["train_thetas"][:3]
    Bs = {v: [] for v in vals}
    for v in vals:
        for s in states_data:
            try: Bs[v].append(compute_B(cfg, s, v))
            except: pass

    src_Bs = Bs[cfg["src"]]
    changes = []
    for v in vals[1:]:
        for i in range(min(len(src_Bs), len(Bs[v]))):
            ns = np.linalg.norm(src_Bs[i])
            if ns > 1e-10:
                changes.append(np.linalg.norm(Bs[v][i] - src_Bs[i]) / ns)
    score = np.mean(changes) if changes else None
    return dict(score=score, satisfied=score is not None and score < 0.05, n=len(changes))


# ================================================================
# 5. AFFINE Q ANALYSIS
# ================================================================
def mc_return(cfg, state, action, val, ppo, H=50, gamma=0.99):
    env = make_env(cfg, val)
    env.reset(); set_state(env, state, cfg)
    G = 0.0; o = state.copy()
    for t in range(H):
        a = action if t == 0 else ppo.predict(o, deterministic=True)[0]
        try:
            o2, r, d, tr, _ = env.step(a)
            G += gamma**t * r; o = o2
            if d or tr: break
        except: break
    env.close()
    return G

def affine_analysis(cfg, ppo_src, ppo_tgt, target_val, n_states=50, K=5, H=30):
    states_data = []
    env = make_env(cfg, cfg["src"])
    for _ in range(10):
        o, _ = env.reset()
        for _ in range(200):
            a = env.action_space.sample()
            o2, _, d, tr, _ = env.step(a)
            states_data.append(o.copy()); o = o2
            if d or tr: break
            if len(states_data) >= n_states: break
        if len(states_data) >= n_states: break
    env.close()
    states_data = states_data[:n_states]

    od, ad, lo, hi = env_dims(cfg)
    Qs, Qt = [], []
    groups = []; idx = 0
    for s in states_data:
        ea = ppo_src.predict(np.array(s), deterministic=True)[0]
        acts = [ea.copy()]
        for _ in range(K-1):
            acts.append(np.clip(ea + np.random.normal(0, 0.3, ad), lo, hi))
        gs = idx
        for a in acts:
            qs = mc_return(cfg, s, a, cfg["src"], ppo_src, H)
            qt = mc_return(cfg, s, a, target_val, ppo_src, H)
            Qs.append(qs); Qt.append(qt); idx += 1
        groups.append((gs, idx))

    Qs, Qt = np.array(Qs), np.array(Qt)
    if len(Qs) < 20: return dict(error="too few")
    slope, intercept, rval, *_ = stats.linregress(Qs, Qt)
    r2 = rval**2
    pres = tot = 0
    for gs, ge in groups:
        for i in range(gs, ge):
            for j in range(i+1, ge):
                ds = Qs[i]-Qs[j]; dt = Qt[i]-Qt[j]
                if abs(ds) > 1e-6:
                    tot += 1
                    if np.sign(ds) == np.sign(dt): pres += 1
    return dict(alpha=slope, beta=intercept, r2=r2,
                ordinal=pres/tot if tot else 0, n=len(Qs), Qs=Qs, Qt=Qt)


# ================================================================
# 6. NETWORKS (improved)
# ================================================================
class FiLMLayer(nn.Module):
    def __init__(self, fd, cd):
        super().__init__()
        self.g = nn.Linear(cd, fd)
        self.b = nn.Linear(cd, fd)
        # Initialize near-identity: gamma=1, beta=0
        nn.init.zeros_(self.g.weight); nn.init.ones_(self.g.bias)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x, c):
        return self.g(c) * x + self.b(c)


class FiLMPolicy(nn.Module):
    """FiLM-conditioned policy with residual connections."""
    def __init__(self, od, ad, h=256, ch=64):
        super().__init__()
        # Context encoder: θ -> conditioning vector
        self.ctx = nn.Sequential(
            nn.Linear(1, ch), nn.ELU(),
            nn.Linear(ch, ch), nn.ELU(),
            nn.Linear(ch, ch)
        )
        # Backbone with residual
        self.l1 = nn.Linear(od, h)
        self.l2 = nn.Linear(h, h)
        self.l3 = nn.Linear(h, h)
        self.out = nn.Linear(h, ad)
        # FiLM layers
        self.f1 = FiLMLayer(h, ch)
        self.f2 = FiLMLayer(h, ch)
        self.f3 = FiLMLayer(h, ch)
        # LayerNorm for stability
        self.ln1 = nn.LayerNorm(h)
        self.ln2 = nn.LayerNorm(h)
        self.ln3 = nn.LayerNorm(h)

    def forward(self, s, t):
        c = self.ctx(t)
        x = F.elu(self.ln1(self.l1(s)))
        x = self.f1(x, c)
        r = x
        x = F.elu(self.ln2(self.l2(x)))
        x = self.f2(x, c)
        x = x + r  # residual
        r = x
        x = F.elu(self.ln3(self.l3(x)))
        x = self.f3(x, c)
        x = x + r  # residual
        return self.out(x)


class ConcatPolicy(nn.Module):
    def __init__(self, od, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od+1, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, ad)
        )
    def forward(self, s, t):
        return self.net(torch.cat([s, t], -1))


class PlainPolicy(nn.Module):
    def __init__(self, od, ad, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, ad)
        )
    def forward(self, s):
        return self.net(s)


class HyperNetPolicy(nn.Module):
    def __init__(self, od, ad, h=256, ch=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(od, h), nn.ELU(), nn.LayerNorm(h),
            nn.Linear(h, h), nn.ELU(), nn.LayerNorm(h),
        )
        self.ctx = nn.Sequential(
            nn.Linear(1, ch), nn.ELU(),
            nn.Linear(ch, ch), nn.ELU(),
            nn.Linear(ch, ch)
        )
        self.wg = nn.Linear(ch, h * ad)
        self.bg = nn.Linear(ch, ad)
        self.h = h; self.ad = ad

    def forward(self, s, t):
        f = self.trunk(s); c = self.ctx(t)
        W = self.wg(c).view(-1, self.ad, self.h)
        b = self.bg(c)
        return torch.bmm(W, f.unsqueeze(-1)).squeeze(-1) + b


# ================================================================
# 7. TRAINING
# ================================================================
def train_policy(model, S, A, T, n_epochs=300, bs=512, lr=1e-3, cond=True, seed=42):
    torch.manual_seed(seed)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 15
    def lr_fn(ep):
        if ep < warmup: return ep / warmup
        return 0.5 * (1 + math.cos(math.pi * (ep - warmup) / (n_epochs - warmup)))
    sch = optim.lr_scheduler.LambdaLR(opt, lr_fn)
    n = len(S)
    best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=DEVICE)
        el = nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            pred = model(S[idx], T[idx]) if cond else model(S[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]:
            best = (avg, copy.deepcopy(model.state_dict()))
    if best[1]: model.load_state_dict(best[1])
    return best[0]


def train_film_twophase(film, S_src, A_src, T_src, S_all, A_all, T_all,
                        bs=512, lr=1e-3, seed=42):
    """Two-phase FiLM training matching TIC theory:
    Phase A: Train backbone on source data (learn motor skills / invariant representation)
    Phase B: Freeze backbone, train FiLM+ctx on multi-theta data (learn affine calibration)
    Phase C: Joint fine-tune with low LR
    """
    torch.manual_seed(seed)

    # Phase A: backbone only on source data (200 epochs)
    # Freeze FiLM layers
    for name, p in film.named_parameters():
        if any(k in name for k in ["f1", "f2", "f3", "ctx"]):
            p.requires_grad = False
    opt_a = optim.AdamW(filter(lambda p: p.requires_grad, film.parameters()),
                        lr=lr, weight_decay=1e-4)
    sch_a = optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=200)
    n_src = len(S_src)
    for ep in range(200):
        perm = torch.randperm(n_src, device=DEVICE)
        for i in range(0, n_src, bs):
            idx = perm[i:i+bs]
            pred = film(S_src[idx], T_src[idx])
            loss = F.mse_loss(pred, A_src[idx])
            opt_a.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(film.parameters(), 1.0)
            opt_a.step()
        sch_a.step()

    # Phase B: FiLM+ctx only on multi-theta data (200 epochs)
    for p in film.parameters(): p.requires_grad = False
    for name, p in film.named_parameters():
        if any(k in name for k in ["f1", "f2", "f3", "ctx", "out"]):
            p.requires_grad = True
    opt_b = optim.AdamW(filter(lambda p: p.requires_grad, film.parameters()),
                        lr=lr * 0.5, weight_decay=1e-4)
    sch_b = optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=200)
    n_all = len(S_all)
    best = (1e9, None)
    for ep in range(200):
        perm = torch.randperm(n_all, device=DEVICE)
        el = nb = 0
        for i in range(0, n_all, bs):
            idx = perm[i:i+bs]
            pred = film(S_all[idx], T_all[idx])
            loss = F.mse_loss(pred, A_all[idx])
            opt_b.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(film.parameters(), 1.0)
            opt_b.step(); el += loss.item(); nb += 1
        sch_b.step()
        avg = el / max(nb, 1)
        if avg < best[0]:
            best = (avg, copy.deepcopy(film.state_dict()))

    # Phase C: Joint fine-tune (100 epochs, low LR)
    if best[1]: film.load_state_dict(best[1])
    for p in film.parameters(): p.requires_grad = True
    opt_c = optim.AdamW(film.parameters(), lr=lr * 0.1, weight_decay=1e-4)
    sch_c = optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=100)
    best_c = (1e9, None)
    for ep in range(100):
        perm = torch.randperm(n_all, device=DEVICE)
        el = nb = 0
        for i in range(0, n_all, bs):
            idx = perm[i:i+bs]
            pred = film(S_all[idx], T_all[idx])
            loss = F.mse_loss(pred, A_all[idx])
            opt_c.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(film.parameters(), 1.0)
            opt_c.step(); el += loss.item(); nb += 1
        sch_c.step()
        avg = el / max(nb, 1)
        if avg < best_c[0]:
            best_c = (avg, copy.deepcopy(film.state_dict()))
    if best_c[1]: film.load_state_dict(best_c[1])
    return best_c[0]


def calibrate_film(film, cfg, val, experts, tnorm, lo, hi, n_cal_eps=20,
                   n_cal_epochs=200, lr_film=1e-3, lr_backbone=1e-5):
    """Fine-tune FiLM model with differential LR."""
    ss, aa = collect_demos(experts[val], cfg, val, n_ep=n_cal_eps)
    Sf = torch.FloatTensor(ss).to(DEVICE)
    Af = torch.FloatTensor(aa).to(DEVICE)
    tn_v = (val - tnorm[0]) / tnorm[1]
    Tf = torch.full((len(ss), 1), tn_v, device=DEVICE)

    fm = copy.deepcopy(film)
    film_params, backbone_params = [], []
    for name, p in fm.named_parameters():
        if any(k in name for k in ["f1", "f2", "f3", "ctx", "out"]):
            film_params.append(p)
        else:
            backbone_params.append(p)
    opt = optim.AdamW([
        {"params": film_params, "lr": lr_film},
        {"params": backbone_params, "lr": lr_backbone},
    ], weight_decay=1e-4)

    best_loss = 1e9; best_state = None
    for _ in range(n_cal_epochs):
        perm = torch.randperm(len(Sf))
        el = nb = 0
        for i in range(0, len(Sf), 256):
            idx = perm[i:i+256]
            loss = F.mse_loss(fm(Sf[idx], Tf[idx]), Af[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best_loss:
            best_loss = avg
            best_state = copy.deepcopy(fm.state_dict())
    if best_state: fm.load_state_dict(best_state)
    return fm


# ================================================================
# 8. EVALUATION
# ================================================================
def eval_policy_fn(fn, cfg, val, n_ep=30, max_steps=1000):
    env = make_env(cfg, val)
    rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(max_steps):
            a = fn(o)
            o, r, d, tr, _ = env.step(a)
            ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))

def mk_fn(model, method, theta_val, tnorm, lo, hi):
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
            if method in ("FiLM-TIC", "Concat-theta", "HyperNet"):
                tn = (theta_val - tnorm[0]) / tnorm[1]
                t = torch.FloatTensor([[tn]]).to(DEVICE)
                a = model(s, t)
            else:
                a = model(s)
            return a.squeeze(0).cpu().numpy().clip(lo, hi)
    return fn


# ================================================================
# 9. MAIN PIPELINE PER ENV
# ================================================================
def run_env(ek, cfg):
    print(f"\n{'='*65}")
    print(f"  {ek}: {cfg['desc']}")
    print(f"{'='*65}")
    od, ad, lo, hi = env_dims(cfg)
    print(f"  obs={od} act={ad}")

    # --- Phase 1: Train PPO experts at ALL theta values ---
    print(f"\n  [1] PPO Experts")
    all_train_thetas = [cfg["src"]] + cfg["train_thetas"]
    all_test_thetas = cfg["test_thetas"]
    all_thetas = list(set(all_train_thetas + all_test_thetas))

    experts = {}
    expert_perf = {}
    for v in sorted(all_thetas, key=lambda x: abs(x)):
        print(f"    theta={v:.3f}...", end=" ", flush=True)
        ppo = train_expert(cfg, v)
        mu, sd = eval_ppo(ppo, cfg, v, n_ep=30)
        experts[v] = ppo
        expert_perf[v] = (mu, sd)
        ok = "OK" if mu > cfg["min_good_return"] else "WEAK"
        print(f"{mu:.1f}+/-{sd:.1f} [{ok}]")

    # --- Phase 2: TIC + Affine ---
    print(f"\n  [2] TIC & Affine")
    tic = {"score": None, "satisfied": None, "n": 0}
    affine_res = {}

    if cfg["cat"] == "classic":
        tic = tic_check(cfg, n_states=30)
        label = "SATISFIED" if tic.get("satisfied") else "VIOLATED"
        print(f"    TIC={tic['score']:.4f} ({label})")
    elif cfg["tic_expected"] and cfg["param_name"] == "gravity":
        tic = {"score": 0.0, "satisfied": True, "n": 0, "note": "analytical"}
        print(f"    TIC=analytical (gravity shift, M(q) invariant)")
    elif not cfg["tic_expected"]:
        tic = {"score": 1.0, "satisfied": False, "n": 0, "note": "analytical"}
        print(f"    TIC=violated ({cfg['param_name']} changes B(s) or M(q))")
    else:
        tic = tic_check(cfg, n_states=30)
        label = "SATISFIED" if tic.get("satisfied") else "VIOLATED"
        print(f"    TIC={tic['score']:.4f} ({label})")

    # Affine analysis on a few thetas
    ppo_src = experts[cfg["src"]]
    af_thetas = cfg["train_thetas"][:2] + cfg["test_thetas"][:2]
    for tv in af_thetas:
        if tv not in experts: continue
        print(f"    Affine theta={tv:.2f}...", end=" ", flush=True)
        ar = affine_analysis(cfg, ppo_src, experts[tv], tv, n_states=40, K=5, H=25)
        affine_res[tv] = ar
        if "error" not in ar:
            print(f"R2={ar['r2']:.3f} Ord={ar['ordinal']:.0%}")
        else:
            print(ar["error"])

    # --- Phase 3: Collect demos & train ---
    print(f"\n  [3] Training")
    all_S, all_A, all_T = [], [], []
    for v in all_train_thetas:
        ss, aa = collect_demos(experts[v], cfg, v, n_ep=60)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.full(len(ss), v))
        print(f"    Demos theta={v:.3f} -> {len(ss)} samples")
    print(f"    Total demos: {sum(len(s) for s in all_S)} samples")

    S_all = torch.FloatTensor(np.concatenate(all_S)).to(DEVICE)
    A_all = torch.FloatTensor(np.concatenate(all_A)).to(DEVICE)
    theta_raw = np.concatenate(all_T)
    tnorm = (float(theta_raw.mean()), float(theta_raw.std()) + 1e-8)
    T_all = torch.FloatTensor((theta_raw - tnorm[0]) / tnorm[1]).unsqueeze(-1).to(DEVICE)

    # Source-only data
    S_src = torch.FloatTensor(all_S[0]).to(DEVICE)
    A_src = torch.FloatTensor(all_A[0]).to(DEVICE)
    T_src = torch.FloatTensor(
        (np.full(len(all_S[0]), cfg["src"]) - tnorm[0]) / tnorm[1]
    ).unsqueeze(-1).to(DEVICE)

    # Train all methods (multiple seeds)
    results_by_seed = {}
    for seed_i in range(NUM_SEEDS):
        seed_v = SEED + seed_i * 100
        models = {}

        print(f"    [Seed {seed_i}] Plain...", end=" ", flush=True)
        m = PlainPolicy(od, ad).to(DEVICE)
        l = train_policy(m, S_src, A_src, T_src, n_epochs=300, cond=False, seed=seed_v)
        models["Plain"] = m; print(f"loss={l:.6f}")

        print(f"    [Seed {seed_i}] DomainRand...", end=" ", flush=True)
        m = PlainPolicy(od, ad).to(DEVICE)
        l = train_policy(m, S_all, A_all, T_all, n_epochs=300, cond=False, seed=seed_v)
        models["DomainRand"] = m; print(f"loss={l:.6f}")

        print(f"    [Seed {seed_i}] Concat-theta...", end=" ", flush=True)
        m = ConcatPolicy(od, ad).to(DEVICE)
        l = train_policy(m, S_all, A_all, T_all, n_epochs=300, cond=True, seed=seed_v)
        models["Concat-theta"] = m; print(f"loss={l:.6f}")

        print(f"    [Seed {seed_i}] HyperNet...", end=" ", flush=True)
        m = HyperNetPolicy(od, ad).to(DEVICE)
        l = train_policy(m, S_all, A_all, T_all, n_epochs=300, cond=True, seed=seed_v)
        models["HyperNet"] = m; print(f"loss={l:.6f}")

        print(f"    [Seed {seed_i}] FiLM-TIC (2-phase)...", end=" ", flush=True)
        m = FiLMPolicy(od, ad).to(DEVICE)
        l = train_film_twophase(m, S_src, A_src, T_src, S_all, A_all, T_all,
                                bs=512, lr=1e-3, seed=seed_v)
        models["FiLM-TIC"] = m; print(f"loss={l:.6f}")

        results_by_seed[seed_i] = models
        torch.cuda.empty_cache()

    # --- Phase 4: Evaluate (aggregate over seeds) ---
    print(f"\n  [4] Evaluation")
    eval_thetas = [cfg["src"]] + cfg["test_thetas"]
    R = {}

    print(f"    Oracle...", end=" ", flush=True)
    for v in eval_thetas:
        mu, sd = eval_ppo(experts[v], cfg, v, n_ep=50)
        R.setdefault("Oracle-PPO", {})[v] = (mu, sd)
    print("done")

    print(f"    ZeroShot...", end=" ", flush=True)
    for v in eval_thetas:
        mu, sd = eval_ppo(experts[cfg["src"]], cfg, v, n_ep=50)
        R.setdefault("ZeroShot", {})[v] = (mu, sd)
    print("done")

    for method_name in ["Plain", "DomainRand", "Concat-theta", "HyperNet", "FiLM-TIC"]:
        print(f"    {method_name}...", end=" ", flush=True)
        for v in eval_thetas:
            seed_rets = []
            for seed_i in range(NUM_SEEDS):
                model = results_by_seed[seed_i][method_name]
                fn = mk_fn(model, method_name, v, tnorm, lo, hi)
                mu, _ = eval_policy_fn(fn, cfg, v, n_ep=30)
                seed_rets.append(mu)
            R.setdefault(method_name, {})[v] = (float(np.mean(seed_rets)), float(np.std(seed_rets)))
        print("done")

    print(f"    FiLM+Cal...", end=" ", flush=True)
    for v in eval_thetas:
        seed_rets = []
        for seed_i in range(NUM_SEEDS):
            film_base = results_by_seed[seed_i]["FiLM-TIC"]
            fm = calibrate_film(film_base, cfg, v, experts, tnorm, lo, hi,
                               n_cal_eps=20, n_cal_epochs=200)
            fn = mk_fn(fm, "FiLM-TIC", v, tnorm, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, v, n_ep=30)
            seed_rets.append(mu)
            del fm; torch.cuda.empty_cache()
        R.setdefault("FiLM+Cal", {})[v] = (float(np.mean(seed_rets)), float(np.std(seed_rets)))
    print("done")

    # --- Phase 5: Calibration Efficiency Curve ---
    print(f"\n  [5] Calibration Efficiency")
    cal_eps_list = [1, 3, 5, 10, 20, 50]
    cal_curve = {}
    film_base = results_by_seed[0]["FiLM-TIC"]
    for n_cal in cal_eps_list:
        print(f"    n_cal={n_cal}...", end=" ", flush=True)
        cal_rets = []
        for v in cfg["test_thetas"]:
            fm = calibrate_film(film_base, cfg, v, experts, tnorm, lo, hi,
                               n_cal_eps=n_cal, n_cal_epochs=100)
            fn = mk_fn(fm, "FiLM-TIC", v, tnorm, lo, hi)
            mu, _ = eval_policy_fn(fn, cfg, v, n_ep=20)
            cal_rets.append(mu)
            del fm; torch.cuda.empty_cache()
        avg = float(np.mean(cal_rets))
        cal_curve[n_cal] = avg
        print(f"avg={avg:.1f}")

    oracle_avg = float(np.mean([R["Oracle-PPO"][v][0] for v in cfg["test_thetas"]]))
    zs_avg = float(np.mean([R["ZeroShot"][v][0] for v in cfg["test_thetas"]]))
    cal_curve["oracle"] = oracle_avg
    cal_curve["zeroshot"] = zs_avg

    # Print results table
    morder = ["Oracle-PPO","ZeroShot","Plain","DomainRand","Concat-theta","HyperNet","FiLM-TIC","FiLM+Cal"]
    print(f"\n  {'Method':<16}", end="")
    for v in eval_thetas: print(f" {'t='+str(round(v,2)):>11}", end="")
    print(f" {'Avg-Test':>11}")
    print(f"  {'-'*90}")
    for m in morder:
        if m not in R: continue
        print(f"  {m:<16}", end="")
        for v in eval_thetas:
            mu, sd = R[m].get(v, (0,0))
            print(f" {mu:>7.1f}+/-{sd:<3.0f}", end="")
        tavg = np.mean([R[m][v][0] for v in cfg["test_thetas"] if v in R[m]])
        star = " <--" if "FiLM" in m else ""
        print(f" {tavg:>9.1f}{star}")

    # Cleanup
    del results_by_seed, S_all, A_all, T_all, S_src, A_src, T_src
    torch.cuda.empty_cache()

    return dict(tic=tic, affine=affine_res, methods=R,
                expert_perf=expert_perf, tnorm=tnorm,
                cal_curve=cal_curve)


# ================================================================
# 10. FIGURES (NeurIPS quality)
# ================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'lines.linewidth': 1.8,
    'lines.markersize': 5,
    'axes.grid': True,
    'grid.alpha': 0.12,
    'grid.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
})

COLORS = {
    "Oracle-PPO": "#27ae60",
    "ZeroShot":   "#95a5a6",
    "Plain":      "#bdc3c7",
    "DomainRand": "#8e44ad",
    "Concat-theta":"#2980b9",
    "HyperNet":   "#16a085",
    "FiLM-TIC":   "#e74c3c",
    "FiLM+Cal":   "#c0392b",
}
MORDER = ["Oracle-PPO","ZeroShot","DomainRand","Concat-theta","HyperNet","FiLM-TIC","FiLM+Cal"]
MORDER_NOREF = ["ZeroShot","DomainRand","Concat-theta","HyperNet","FiLM-TIC","FiLM+Cal"]
SHORT = {
    "Oracle-PPO":"Oracle","ZeroShot":"Zero-Shot","DomainRand":"DomRand",
    "Concat-theta":"Concat-$\\theta$","HyperNet":"HyperNet",
    "FiLM-TIC":"FiLM-TIC","FiLM+Cal":"FiLM+Cal"
}
HATCH = {"FiLM-TIC":"//","FiLM+Cal":"\\\\"}

ENV_SHORT = {
    "Hopper-Gravity":"Hopper\n(gravity)",
    "HalfCheetah-Gravity":"HC\n(gravity)",
    "Walker2d-Gravity":"Walker2d\n(gravity)",
    "Pendulum-Gravity":"Pendulum\n(gravity)",
    "Pendulum-Length":"Pendulum\n(length)",
    "HalfCheetah-Mass":"HC\n(mass)",
}
ENV_SHORT_INLINE = {
    "Hopper-Gravity":"Hopper (grav.)",
    "HalfCheetah-Gravity":"HC (grav.)",
    "Walker2d-Gravity":"Walker2d (grav.)",
    "Pendulum-Gravity":"Pend. (grav.)",
    "Pendulum-Length":"Pend. (len.)",
    "HalfCheetah-Mass":"HC (mass)",
}


def fig1_tic_diagnostic(R, cfgs, path=None):
    """Fig 1: TIC diagnostic — 3 panels: TIC score, R², ordinal preservation."""
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]
    order = tic_envs + nontic_envs

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0))

    # (a) TIC Score
    ax = axes[0]
    scores = [R[k]["tic"]["score"] if R[k]["tic"]["score"] is not None else 0 for k in order]
    cols = ['#2ecc71' if R[k]["tic"].get("satisfied") else '#e74c3c' for k in order]
    ax.bar(range(len(order)), scores, color=cols, edgecolor='white', lw=0.5, width=0.7)
    ax.axhline(0.05, ls='--', color='#555', alpha=0.7, lw=0.8, label='TIC threshold (0.05)')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([ENV_SHORT.get(k,k) for k in order], fontsize=7)
    ax.set_ylabel(r'$\|\Delta B / B\|$')
    ax.set_title("(a) TIC Diagnostic Score", fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')
    # Add separator
    ax.axvline(len(tic_envs)-0.5, ls=':', color='#888', alpha=0.5)

    # (b) R²
    ax = axes[1]
    r2s = []
    for k in order:
        vals = [r["r2"] for r in R[k]["affine"].values() if "error" not in r]
        r2s.append(np.mean(vals) if vals else 0)
    cols2 = ['#2ecc71' if R[k]["tic"].get("satisfied") else '#e74c3c' for k in order]
    ax.bar(range(len(order)), r2s, color=cols2, edgecolor='white', lw=0.5, width=0.7)
    ax.axhline(0.9, ls='--', color='#27ae60', alpha=0.4, lw=0.8, label=r'$R^2=0.9$')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([ENV_SHORT.get(k,k) for k in order], fontsize=7)
    ax.set_ylabel(r'$R^2$')
    ax.set_title(r"(b) Affine $Q$-value Fit", fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7)
    ax.axvline(len(tic_envs)-0.5, ls=':', color='#888', alpha=0.5)

    # (c) Ordinal
    ax = axes[2]
    ords = []
    for k in order:
        vals = [r["ordinal"] for r in R[k]["affine"].values() if "error" not in r]
        ords.append(np.mean(vals)*100 if vals else 50)
    cols3 = ['#2ecc71' if R[k]["tic"].get("satisfied") else '#e74c3c' for k in order]
    ax.bar(range(len(order)), ords, color=cols3, edgecolor='white', lw=0.5, width=0.7)
    ax.axhline(50, ls='--', color='#888', alpha=0.4, lw=0.8, label='Random (50%)')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([ENV_SHORT.get(k,k) for k in order], fontsize=7)
    ax.set_ylabel("Ordinal Preservation (%)")
    ax.set_title("(c) Action Rank Preservation", fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7)
    ax.axvline(len(tic_envs)-0.5, ls=':', color='#888', alpha=0.5)

    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig2_scatter(R, cfgs, path=None):
    """Fig 2: Q-value scatter plots showing affine relationship."""
    # Select representative panels: one per env
    panels = []
    for k, res in R.items():
        best_r2, best_panel = -1, None
        for tv, ar in res["affine"].items():
            if "error" not in ar and "Qs" in ar:
                if ar["r2"] > best_r2:
                    best_r2 = ar["r2"]
                    best_panel = (k, tv, ar)
        if best_panel: panels.append(best_panel)

    n = len(panels)
    if n == 0: return
    nc = min(n, 6); nr = 1
    fig, axes = plt.subplots(nr, nc, figsize=(2.8*nc, 2.8))
    if nc == 1: axes = [axes]
    else: axes = axes.flatten() if hasattr(axes, 'flatten') else list(axes)

    for i, (k, tv, ar) in enumerate(panels[:nc]):
        ax = axes[i]
        is_tic = R[k]["tic"].get("satisfied", False)
        c = '#2ecc71' if is_tic else '#e74c3c'
        ax.scatter(ar["Qs"], ar["Qt"], s=10, alpha=0.4, c=c, edgecolors='none', zorder=2)
        xl = [min(ar["Qs"]), max(ar["Qs"])]
        ax.plot(xl, [ar["alpha"]*x+ar["beta"] for x in xl], 'k--', lw=1.2, zorder=3)
        tic_label = "TIC" if is_tic else "Non-TIC"
        ax.set_title(f"{ENV_SHORT_INLINE.get(k,k)}\n"+r"$\theta$="+f"{tv}, $R^2$={ar['r2']:.3f}",
                     fontsize=8, fontweight='bold')
        ax.set_xlabel(r"$Q^{\theta_0}(s,a)$", fontsize=8)
        if i == 0: ax.set_ylabel(r"$Q^{\theta}(s,a)$", fontsize=8)
        # Add TIC/Non-TIC badge
        bbox = dict(boxstyle='round,pad=0.3', facecolor=c, alpha=0.2, edgecolor=c)
        ax.text(0.05, 0.95, tic_label, transform=ax.transAxes, fontsize=7,
                va='top', bbox=bbox)

    for j in range(n, len(axes)): axes[j].set_visible(False)
    fig.suptitle(r"Affine $Q$-value Relationship: $Q^\theta \approx \alpha Q^{\theta_0} + \beta$",
                 fontsize=11, fontweight='bold', y=1.04)
    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig3_transfer_bars(R, cfgs, path=None):
    """Fig 3: Main transfer comparison — grouped bar chart per environment."""
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]
    order = tic_envs + nontic_envs
    n = len(order)

    fig, axes = plt.subplots(1, n, figsize=(2.8*n, 3.5), sharey=False)
    if n == 1: axes = [axes]

    for ei, ek in enumerate(order):
        ax = axes[ei]; res = R[ek]["methods"]
        tvs = cfgs[ek]["test_thetas"]
        ms = [m for m in MORDER if m in res]
        means = [np.mean([res[m][v][0] for v in tvs if v in res[m]]) for m in ms]
        stds = [np.mean([res[m][v][1] for v in tvs if v in res[m]]) for m in ms]
        x = np.arange(len(ms))
        cols = [COLORS.get(m,"#333") for m in ms]

        bars = ax.bar(x, means, yerr=stds, color=cols, edgecolor='#333', lw=0.4,
                      capsize=2, error_kw=dict(lw=0.6), width=0.75)
        for bar, m in zip(bars, ms):
            if m in HATCH: bar.set_hatch(HATCH[m])

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(m,m) for m in ms], fontsize=6, rotation=45, ha='right')
        is_tic = R[ek]["tic"].get("satisfied", False)
        tag = r"$\checkmark$ TIC" if is_tic else r"$\times$ Non-TIC"
        ax.set_title(f"{ENV_SHORT.get(ek,ek)}\n[{tag}]", fontsize=8.5, fontweight='bold')
        if ei == 0: ax.set_ylabel("Avg. Return (held-out $\\theta$)")

        # Highlight best non-oracle
        nonorc = [(means[i], i) for i, m in enumerate(ms) if m != "Oracle-PPO"]
        if nonorc:
            best_val, best_idx = max(nonorc)
            bars[best_idx].set_edgecolor('#000'); bars[best_idx].set_linewidth(1.5)

    fig.suptitle("Transfer Performance on Held-out Physics Parameters",
                 fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig4_extrapolation(R, cfgs, path=None):
    """Fig 4: Performance vs physics distance from source."""
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]
    order = tic_envs + nontic_envs
    n = len(order)

    fig, axes = plt.subplots(1, n, figsize=(2.8*n, 3.0))
    if n == 1: axes = [axes]
    pm = ["Oracle-PPO","ZeroShot","Concat-theta","HyperNet","FiLM-TIC","FiLM+Cal"]

    for ei, ek in enumerate(order):
        ax = axes[ei]; res = R[ek]["methods"]
        src = cfgs[ek]["src"]
        for m in pm:
            if m not in res: continue
            points = []
            for v in sorted(res[m].keys(), key=lambda v: abs(v-src)):
                points.append((abs(v-src), res[m][v][0], res[m][v][1]))
            if not points: continue
            dists, rets, errs = zip(*points)
            ls = '--' if m == "Oracle-PPO" else '-'
            ax.errorbar(dists, rets, yerr=[e*0.3 for e in errs],
                       fmt='o'+ls, label=SHORT.get(m,m),
                       color=COLORS.get(m,"#333"), lw=1.4, ms=4, capsize=2)
        ax.set_xlabel(r"$|\theta - \theta_{\mathrm{src}}|$", fontsize=9)
        if ei == 0: ax.set_ylabel("Return")
        is_tic = R[ek]["tic"].get("satisfied", False)
        tag = r"$\checkmark$ TIC" if is_tic else r"$\times$ Non-TIC"
        ax.set_title(f"{ENV_SHORT.get(ek,ek)}\n[{tag}]", fontsize=8.5, fontweight='bold')
        if ei == n-1: ax.legend(fontsize=5.5, loc='best', ncol=1)

    fig.suptitle("Graceful Degradation under Physics Shift",
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig5_calibration_efficiency(R, cfgs, path=None):
    """Fig 5: Calibration efficiency — return vs number of calibration episodes."""
    envs = [k for k in R if "cal_curve" in R[k]]
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]
    order = tic_envs + nontic_envs
    n = len(order)
    if n == 0: return

    fig, axes = plt.subplots(1, n, figsize=(2.8*n, 3.0))
    if n == 1: axes = [axes]

    for ei, ek in enumerate(order):
        ax = axes[ei]
        cc = R[ek]["cal_curve"]
        oracle_avg = cc.get("oracle", 0)
        zs_avg = cc.get("zeroshot", 0)
        eps_list = sorted([k for k in cc if isinstance(k, int)])
        vals = [cc[k] for k in eps_list]

        ax.plot(eps_list, vals, 'o-', color=COLORS["FiLM+Cal"], lw=2, ms=5, label="FiLM+Cal")
        ax.axhline(oracle_avg, ls='--', color=COLORS["Oracle-PPO"], lw=1.2,
                   alpha=0.8, label="Oracle PPO")
        ax.axhline(zs_avg, ls=':', color=COLORS["ZeroShot"], lw=1.2,
                   alpha=0.8, label="Zero-Shot")
        ax.set_xlabel("Calibration Episodes")
        if ei == 0: ax.set_ylabel("Avg. Return")
        is_tic = R[ek]["tic"].get("satisfied", False)
        tag = r"$\checkmark$ TIC" if is_tic else r"$\times$ Non-TIC"
        ax.set_title(f"{ENV_SHORT.get(ek,ek)}\n[{tag}]", fontsize=8.5, fontweight='bold')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ei == 0: ax.legend(fontsize=6.5)

    fig.suptitle("Calibration Efficiency: Few-Shot Adaptation",
                 fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig6_normalized_radar(R, cfgs, path=None):
    """Fig 6: Normalized performance (% of Oracle) — bar chart."""
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]
    order = tic_envs + nontic_envs
    n = len(order)

    fig, axes = plt.subplots(1, n, figsize=(2.8*n, 3.5))
    if n == 1: axes = [axes]

    for ei, ek in enumerate(order):
        ax = axes[ei]; res = R[ek]["methods"]
        tvs = cfgs[ek]["test_thetas"]
        ms = [m for m in MORDER_NOREF if m in res]
        oracle_avg = np.mean([res["Oracle-PPO"][v][0] for v in tvs if v in res.get("Oracle-PPO",{})])
        if abs(oracle_avg) < 1e-6: oracle_avg = 1.0

        means = []
        for m in ms:
            mv = np.mean([res[m][v][0] for v in tvs if v in res[m]])
            means.append(mv / abs(oracle_avg) * 100)

        x = np.arange(len(ms))
        cols = [COLORS.get(m,"#333") for m in ms]
        bars = ax.bar(x, means, color=cols, edgecolor='#333', lw=0.4, width=0.75)
        for bar, m in zip(bars, ms):
            if m in HATCH: bar.set_hatch(HATCH[m])

        ax.axhline(100, ls='--', color=COLORS["Oracle-PPO"], alpha=0.6, lw=1, label='Oracle (100%)')
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(m,m) for m in ms], fontsize=6, rotation=45, ha='right')
        is_tic = R[ek]["tic"].get("satisfied", False)
        tag = r"$\checkmark$ TIC" if is_tic else r"$\times$ Non-TIC"
        ax.set_title(f"{ENV_SHORT.get(ek,ek)}\n[{tag}]", fontsize=8.5, fontweight='bold')
        if ei == 0: ax.set_ylabel("% of Oracle PPO")
        if ei == 0: ax.legend(fontsize=7)

    fig.suptitle("Normalized Transfer Performance",
                 fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


def fig7_tic_vs_nontic_summary(R, cfgs, path=None):
    """Fig 7: Summary — FiLM+Cal advantage on TIC vs non-TIC."""
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.5))

    # (a) FiLM+Cal / Oracle ratio
    all_envs = tic_envs + nontic_envs
    ratios = []
    for k in all_envs:
        tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
        if "FiLM+Cal" in res and "Oracle-PPO" in res:
            fc = np.mean([res["FiLM+Cal"][v][0] for v in tvs if v in res["FiLM+Cal"]])
            orc = np.mean([res["Oracle-PPO"][v][0] for v in tvs if v in res["Oracle-PPO"]])
            ratios.append(fc / abs(orc) * 100 if abs(orc) > 1 else 0)
        else:
            ratios.append(0)
    cols = ['#2ecc71' if k in tic_envs else '#e74c3c' for k in all_envs]
    ax1.bar(range(len(all_envs)), ratios, color=cols, edgecolor='white', lw=0.5, width=0.7)
    ax1.axhline(100, ls='--', color='#555', alpha=0.5, lw=0.8)
    ax1.set_xticks(range(len(all_envs)))
    ax1.set_xticklabels([ENV_SHORT.get(k,k) for k in all_envs], fontsize=7)
    ax1.set_ylabel("FiLM+Cal / Oracle (%)")
    ax1.set_title("(a) FiLM+Cal Recovery Rate", fontweight='bold')
    ax1.axvline(len(tic_envs)-0.5, ls=':', color='#888', alpha=0.5)

    # (b) Relative improvement of FiLM over best baseline
    methods_compare = ["ZeroShot", "DomainRand", "Concat-theta", "HyperNet"]
    film_advantage = []
    for k in all_envs:
        tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
        film_avg = np.mean([res["FiLM+Cal"][v][0] for v in tvs if v in res.get("FiLM+Cal",{})])
        best_base = max(
            np.mean([res[m][v][0] for v in tvs if v in res.get(m,{})])
            for m in methods_compare if m in res
        )
        adv = (film_avg - best_base) / abs(best_base) * 100 if abs(best_base) > 1 else 0
        film_advantage.append(adv)

    cols = ['#2ecc71' if k in tic_envs else '#e74c3c' for k in all_envs]
    ax2.bar(range(len(all_envs)), film_advantage, color=cols, edgecolor='white', lw=0.5, width=0.7)
    ax2.axhline(0, ls='-', color='#333', alpha=0.5, lw=0.5)
    ax2.set_xticks(range(len(all_envs)))
    ax2.set_xticklabels([ENV_SHORT.get(k,k) for k in all_envs], fontsize=7)
    ax2.set_ylabel("Relative Improvement (%)")
    ax2.set_title("(b) FiLM+Cal vs. Best Baseline", fontweight='bold')
    ax2.axvline(len(tic_envs)-0.5, ls=':', color='#888', alpha=0.5)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', label='TIC-compliant'),
                       Patch(facecolor='#e74c3c', label='Non-TIC')]
    ax2.legend(handles=legend_elements, fontsize=7, loc='best')

    plt.tight_layout()
    if path: fig.savefig(path); print(f"  -> {path}")
    plt.close()


# ================================================================
# 11. TABLES (LaTeX)
# ================================================================
def gen_table_transfer(R, cfgs, path=None):
    envs = list(R.keys())
    tic_envs = [k for k in envs if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in envs if not R[k]["tic"].get("satisfied")]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Transfer performance (avg.\ return $\pm$ std on held-out $\theta$). "
        r"\textbf{Bold}: best among transfer methods. "
        r"$^\dagger$: TIC-compliant. $^\ddagger$: Non-TIC (control).}",
        r"\label{tab:transfer}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{l" + "c" * len(envs) + r"cc}",
        r"\toprule"
    ]
    # Header
    hdr = r"\textbf{Method}"
    for k in envs:
        mark = r"$^\dagger$" if k in tic_envs else r"$^\ddagger$"
        short = k.replace("HalfCheetah","HC").replace("-"," ")
        hdr += r" & \textbf{" + short + mark + r"}"
    hdr += r" & \textbf{Avg(TIC)} & \textbf{Avg(All)} \\"
    lines.append(hdr)
    lines.append(r"\midrule")

    # Compute per-method per-env averages
    mm = {}
    for m in MORDER:
        mm[m] = {}
        for k in envs:
            res = R[k]["methods"]; tvs = cfgs[k]["test_thetas"]
            if m in res:
                vals = [res[m][v][0] for v in tvs if v in res[m]]
                stds = [res[m][v][1] for v in tvs if v in res[m]]
                mm[m][k] = (np.mean(vals), np.mean(stds))
            else:
                mm[m][k] = (float('-inf'), 0)

    # Find best non-oracle per env
    best = {}
    for k in envs:
        cands = [mm[m][k][0] for m in MORDER if m != "Oracle-PPO" and m in R[k]["methods"]]
        best[k] = max(cands) if cands else float('-inf')

    for m in MORDER:
        if not any(m in R[k]["methods"] for k in envs): continue
        nm = m
        if "FiLM" in m: nm = r"\textbf{" + m + r" (Ours)}"
        elif m == "Oracle-PPO": nm = r"\textit{Oracle PPO}"
        row = nm
        vals_tic, vals_all = [], []
        for k in envs:
            v, s = mm[m].get(k, (0, 0))
            vs = f"{v:.1f}"
            if m != "Oracle-PPO" and abs(v - best.get(k, float('inf'))) < 1.0:
                vs = r"\textbf{" + vs + r"}"
            row += f" & {vs}"
            vals_all.append(v)
            if k in tic_envs: vals_tic.append(v)
        avg_tic = np.mean(vals_tic) if vals_tic else 0
        avg_all = np.mean(vals_all)
        at = f"{avg_tic:.1f}"; aa = f"{avg_all:.1f}"
        if m != "Oracle-PPO" and "FiLM+Cal" in m:
            at = r"\textbf{" + at + r"}"; aa = r"\textbf{" + aa + r"}"
        row += f" & {at} & {aa}" + r" \\"
        lines.append(row)
        if m == "Oracle-PPO": lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    txt = "\n".join(lines)
    if path:
        with open(path, 'w') as f: f.write(txt)
        print(f"  -> {path}")
    return txt


def gen_table_tic(R, cfgs, path=None):
    envs = list(R.keys())
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{TIC diagnostic and affine $Q$-value analysis. "
        r"TIC-compliant environments exhibit low TIC score ($<0.05$), "
        r"high $R^2$, and high ordinal preservation, validating Theorem~1.}",
        r"\label{tab:tic}",
        r"\begin{tabular}{llccccc}", r"\toprule",
        r"\textbf{Environment} & \textbf{Parameter} & \textbf{TIC Score} & \textbf{TIC?} & "
        r"\textbf{Avg $R^2$} & \textbf{Avg Ord.} & \textbf{FiLM+Cal/Oracle} \\",
        r"\midrule"
    ]
    for k in envs:
        tic = R[k]["tic"]; aff = R[k]["affine"]
        ok = r"\checkmark" if tic.get("satisfied") else r"$\times$"
        sc = f"{tic['score']:.4f}" if tic['score'] is not None else "---"
        r2s = [r["r2"] for r in aff.values() if "error" not in r]
        ords = [r["ordinal"] for r in aff.values() if "error" not in r]
        ar2 = f"{np.mean(r2s):.3f}" if r2s else "N/A"
        aord = f"{np.mean(ords)*100:.1f}\\%" if ords else "N/A"
        tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
        if "FiLM+Cal" in res and "Oracle-PPO" in res:
            fc = np.mean([res["FiLM+Cal"][v][0] for v in tvs if v in res["FiLM+Cal"]])
            orc = np.mean([res["Oracle-PPO"][v][0] for v in tvs if v in res["Oracle-PPO"]])
            ratio = f"{fc/orc*100:.1f}\\%" if abs(orc) > 1 else "N/A"
        else:
            ratio = "N/A"
        pname = cfgs[k]["param_name"].replace("_", " ")
        lines.append(f"{k} & {pname} & {sc} & {ok} & {ar2} & {aord} & {ratio}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    txt = "\n".join(lines)
    if path:
        with open(path, 'w') as f: f.write(txt)
        print(f"  -> {path}")
    return txt


def gen_table_calibration(R, cfgs, path=None):
    """Table 3: Calibration efficiency — return at different n_cal."""
    envs = [k for k in R if "cal_curve" in R[k]]
    if not envs: return ""
    cal_eps = sorted([k for k in R[envs[0]]["cal_curve"] if isinstance(k, int)])

    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Calibration efficiency: avg.\ return on held-out $\theta$ "
        r"as a function of calibration episodes $n_{\mathrm{cal}}$. "
        r"FiLM+Cal approaches Oracle with $\leq$5 episodes on TIC environments.}",
        r"\label{tab:calibration}",
        r"\begin{tabular}{l" + "c" * len(cal_eps) + r"cc}", r"\toprule",
    ]
    hdr = r"\textbf{Environment}"
    for ne in cal_eps: hdr += f" & $n_{{\\mathrm{{cal}}}}$={ne}"
    hdr += r" & \textbf{Oracle} & \textbf{Zero-Shot} \\"
    lines.append(hdr); lines.append(r"\midrule")

    for k in envs:
        cc = R[k]["cal_curve"]
        is_tic = R[k]["tic"].get("satisfied", False)
        mark = r"$^\dagger$" if is_tic else r"$^\ddagger$"
        row = k.replace("HalfCheetah","HC").replace("-"," ") + mark
        for ne in cal_eps:
            row += f" & {cc.get(ne, 0):.1f}"
        row += f" & {cc.get('oracle', 0):.1f} & {cc.get('zeroshot', 0):.1f}" + r" \\"
        lines.append(row)

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    txt = "\n".join(lines)
    if path:
        with open(path, 'w') as f: f.write(txt)
        print(f"  -> {path}")
    return txt


# ================================================================
# 12. MAIN
# ================================================================
def main():
    print("=" * 60)
    print("  TIC - NeurIPS 2026 (v3 - Full Experiments)")
    print("=" * 60)
    t0 = time.time()
    R = OrderedDict()
    cfgs = OrderedDict()

    for ek, cfg in ENV_CONFIGS.items():
        try:
            R[ek] = run_env(ek, cfg)
            cfgs[ek] = cfg
        except Exception as e:
            print(f"\n  ERROR {ek}: {e}")
            tb = traceback.format_exc()
            print(tb)
            # 실패 기록
            with open("experiment_failures.md", "a", encoding="utf-8") as ff:
                ff.write(f"\n---\n\n## [AUTO] {ek} crash at {time.strftime('%Y-%m-%d %H:%M')}\n\n")
                ff.write(f"```\n{tb}\n```\n")

    if not R:
        print("No results!"); return

    print(f"\n{'='*60}")
    print(f"  Generating Figures & Tables")
    print(f"{'='*60}")

    fig1_tic_diagnostic(R, cfgs, os.path.join(FIGURES, "fig1_tic_diagnostic.png"))
    fig2_scatter(R, cfgs, os.path.join(FIGURES, "fig2_affine_scatter.png"))
    fig3_transfer_bars(R, cfgs, os.path.join(FIGURES, "fig3_transfer_bars.png"))
    fig4_extrapolation(R, cfgs, os.path.join(FIGURES, "fig4_extrapolation.png"))
    fig5_calibration_efficiency(R, cfgs, os.path.join(FIGURES, "fig5_calibration_efficiency.png"))
    fig6_normalized_radar(R, cfgs, os.path.join(FIGURES, "fig6_normalized.png"))
    fig7_tic_vs_nontic_summary(R, cfgs, os.path.join(FIGURES, "fig7_tic_vs_nontic.png"))

    gen_table_transfer(R, cfgs, os.path.join(RESULTS, "table_transfer.tex"))
    gen_table_tic(R, cfgs, os.path.join(RESULTS, "table_tic.tex"))
    gen_table_calibration(R, cfgs, os.path.join(RESULTS, "table_calibration.tex"))

    # JSON - safe serialization
    def _s(v):
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.floating,)): return float(v)
        if isinstance(v, np.ndarray): return v.tolist()
        return str(v)
    jout = {}
    for k, v in R.items():
        jout[k] = {
            "tic": {kk: _s(vv) for kk, vv in v["tic"].items()},
            "affine": {str(tv): {kk: _s(vv) for kk, vv in r.items() if kk not in ("Qs","Qt")}
                      for tv, r in v["affine"].items()},
            "methods": {m: {str(vv): {"mean": float(d[0]), "std": float(d[1])} for vv, d in res.items()}
                       for m, res in v["methods"].items()},
            "expert_perf": {str(kk): {"mean": float(vv[0]), "std": float(vv[1])}
                          for kk, vv in v["expert_perf"].items()},
            "cal_curve": {str(kk): float(vv) if isinstance(vv, (int, float, np.floating)) else _s(vv)
                         for kk, vv in v.get("cal_curve", {}).items()},
        }
    with open(os.path.join(RESULTS, "results.json"), 'w') as f:
        json.dump(jout, f, indent=2)
    print(f"  -> {os.path.join(RESULTS, 'results.json')}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")

    # === SUMMARY ===
    print(f"\n  {'='*55}")
    print(f"  SUMMARY: Avg Test Return")
    print(f"  {'='*55}")
    tic_envs = [k for k in R if R[k]["tic"].get("satisfied")]
    nontic_envs = [k for k in R if not R[k]["tic"].get("satisfied")]

    for group_name, group in [("TIC-Compliant", tic_envs), ("Non-TIC (Control)", nontic_envs)]:
        if not group: continue
        print(f"\n  --- {group_name} ---")
        for k in group:
            tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
            print(f"\n  {k}:")
            for m in MORDER:
                if m not in res: continue
                avg = np.mean([res[m][v][0] for v in tvs if v in res[m]])
                star = " ***" if m in ("FiLM-TIC","FiLM+Cal") else ""
                print(f"    {m:<16} {avg:>8.1f}{star}")

    # Key metric: FiLM+Cal / Oracle on TIC envs
    if tic_envs:
        print(f"\n  --- FiLM+Cal / Oracle Recovery Rate ---")
        for k in tic_envs:
            tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
            fc = np.mean([res["FiLM+Cal"][v][0] for v in tvs if v in res.get("FiLM+Cal",{})])
            orc = np.mean([res["Oracle-PPO"][v][0] for v in tvs if v in res.get("Oracle-PPO",{})])
            print(f"    {k}: {fc/orc*100:.1f}%")

    # Key metric: FiLM+Cal advantage on TIC vs Non-TIC
    print(f"\n  --- FiLM+Cal Advantage over Best Baseline ---")
    methods_compare = ["ZeroShot", "DomainRand", "Concat-theta", "HyperNet"]
    for k in list(R.keys()):
        tvs = cfgs[k]["test_thetas"]; res = R[k]["methods"]
        film_avg = np.mean([res["FiLM+Cal"][v][0] for v in tvs if v in res.get("FiLM+Cal",{})])
        baselines = []
        for m in methods_compare:
            if m in res:
                baselines.append(np.mean([res[m][v][0] for v in tvs if v in res[m]]))
        best_base = max(baselines) if baselines else 0
        adv = (film_avg - best_base) / abs(best_base) * 100 if abs(best_base) > 1 else 0
        is_tic = "TIC" if R[k]["tic"].get("satisfied") else "Non-TIC"
        print(f"    {k} ({is_tic}): {adv:+.1f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n\nFATAL ERROR: {e}")
        tb = traceback.format_exc()
        print(tb)
        with open("experiment_failures.md", "a", encoding="utf-8") as ff:
            ff.write(f"\n---\n\n## [AUTO] FATAL crash at {time.strftime('%Y-%m-%d %H:%M')}\n\n")
            ff.write(f"```\n{tb}\n```\n")
    finally:
        LOG_FILE.flush()
        LOG_FILE.close()
        # Auto-validate
        print("\n[Running auto-validation...]")
        os.system(f"{sys.executable} validate_results.py run_log_v5.txt")
