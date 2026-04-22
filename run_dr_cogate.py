#!/usr/bin/env python3
"""
W4 response: CoGATE adapters on top of DR-trained base policy.
Addresses reviewer concern: "Why not apply CoGATE on top of DR base?"

Approach:
1. Train DR policy (reuse cached DR-Large with matched 3-layer 256-hidden arch)
2. Extract DR actor as frozen base
3. Add factored gated LoRA adapters on top
4. Train Phase 2 (gates+LoRA) using oracle demonstrations
5. Compare: DR-zero, DR+LoRA, DR+CoGATE (zero-shot + few-shot), CoGATE (BC base)
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG = open("run_log_dr_cogate.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.envs import set_multi_physics
from src.models import FactoredGate

D_THETA = 5; SEED = 42
ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3; N_DEMO = 50; N_FS_DEMO = 20
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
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

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)


class DomainRandomizationEnv(gym.Wrapper):
    def __init__(self, env_id, train_thetas):
        env = gym.make(env_id)
        super().__init__(env)
        self._env_id = env_id
        self._train_thetas = train_thetas

    def reset(self, **kwargs):
        idx = np.random.randint(len(self._train_thetas))
        theta = self._train_thetas[idx]
        set_multi_physics(self.env, self._env_id, list(zip(PARAM_NAMES, theta)))
        return self.env.reset(**kwargs)


class DRCoGATE(nn.Module):
    """DR-Large base + factored gated LoRA adapters.
    Base is extracted from DR-Large PPO (3-layer, 256-hidden, Tanh).
    LoRA adapters with factored multiplicative gates are added on top.
    """
    def __init__(self, ppo_model, rank=4, d_theta=5):
        super().__init__()
        self.rank = rank
        policy = ppo_model.policy
        layers = list(policy.mlp_extractor.policy_net.children())

        # Extract linear layers from DR policy (Tanh activations between)
        linears = [l for l in layers if isinstance(l, nn.Linear)]
        self.l1 = copy.deepcopy(linears[0])  # od -> 256
        self.l2 = copy.deepcopy(linears[1])  # 256 -> 256
        self.l3 = copy.deepcopy(linears[2])  # 256 -> 256
        self.out = copy.deepcopy(policy.action_net)  # 256 -> ad

        # Freeze base
        for p in self.l1.parameters(): p.requires_grad = False
        for p in self.l2.parameters(): p.requires_grad = False
        for p in self.l3.parameters(): p.requires_grad = False
        for p in self.out.parameters(): p.requires_grad = False

        od = self.l1.in_features
        h = self.l1.out_features
        ad = self.out.out_features

        # Factored gates
        self.gate1 = FactoredGate(d_theta, rank)
        self.gate2 = FactoredGate(d_theta, rank)
        self.gate3 = FactoredGate(d_theta, rank)
        self.gate_out = FactoredGate(d_theta, rank)

        # LoRA adapters (B initialized to zero)
        self.lora1_A = nn.Parameter(torch.randn(od, rank) / (od ** 0.5))
        self.lora1_B = nn.Parameter(torch.zeros(rank, h))
        self.lora2_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora2_B = nn.Parameter(torch.zeros(rank, h))
        self.lora3_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora3_B = nn.Parameter(torch.zeros(rank, h))
        self.lora_out_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora_out_B = nn.Parameter(torch.zeros(rank, ad))

    def forward(self, s, t=None):
        if t is not None:
            g1 = self.gate1(t)
            g2 = self.gate2(t)
            g3 = self.gate3(t)
            g_out = self.gate_out(t)
        else:
            g1 = g2 = g3 = g_out = torch.zeros(s.shape[0], self.rank, device=s.device)

        # Layer 1 (DR uses Tanh, no LayerNorm, no residual)
        lora1 = (s @ self.lora1_A) * g1 @ self.lora1_B
        x = torch.tanh(self.l1(s) + lora1)
        # Layer 2
        lora2 = (x @ self.lora2_A) * g2 @ self.lora2_B
        x = torch.tanh(self.l2(x) + lora2)
        # Layer 3
        lora3 = (x @ self.lora3_A) * g3 @ self.lora3_B
        x = torch.tanh(self.l3(x) + lora3)
        # Output
        lora_out = (x @ self.lora_out_A) * g_out @ self.lora_out_B
        return self.out(x) + lora_out

    def adapt_params(self):
        return [p for n, p in self.named_parameters()
                if "lora" in n or "gate" in n]

    def n_adapt_params(self):
        return sum(p.numel() for p in self.adapt_params())


class DRLoRA(nn.Module):
    """DR-Large base + unconditional LoRA (no gates, for few-shot only)."""
    def __init__(self, ppo_model, rank=8):
        super().__init__()
        policy = ppo_model.policy
        layers = list(policy.mlp_extractor.policy_net.children())
        linears = [l for l in layers if isinstance(l, nn.Linear)]
        self.l1 = copy.deepcopy(linears[0])
        self.l2 = copy.deepcopy(linears[1])
        self.l3 = copy.deepcopy(linears[2])
        self.out = copy.deepcopy(policy.action_net)
        for p in self.l1.parameters(): p.requires_grad = False
        for p in self.l2.parameters(): p.requires_grad = False
        for p in self.l3.parameters(): p.requires_grad = False
        for p in self.out.parameters(): p.requires_grad = False

        od = self.l1.in_features; h = self.l1.out_features; ad = self.out.out_features
        self.lora1_A = nn.Parameter(torch.randn(od, rank) / (od ** 0.5))
        self.lora1_B = nn.Parameter(torch.zeros(rank, h))
        self.lora2_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora2_B = nn.Parameter(torch.zeros(rank, h))
        self.lora3_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora3_B = nn.Parameter(torch.zeros(rank, h))
        self.lora_out_A = nn.Parameter(torch.randn(h, rank) / (h ** 0.5))
        self.lora_out_B = nn.Parameter(torch.zeros(rank, ad))

    def forward(self, s):
        x = torch.tanh(self.l1(s) + (s @ self.lora1_A) @ self.lora1_B)
        x = torch.tanh(self.l2(x) + (x @ self.lora2_A) @ self.lora2_B)
        x = torch.tanh(self.l3(x) + (x @ self.lora3_A) @ self.lora3_B)
        return self.out(x) + (x @ self.lora_out_A) @ self.lora_out_B

    def lora_params(self):
        return [p for n, p in self.named_parameters() if "lora" in n]

    def n_lora_params(self):
        return sum(p.numel() for p in self.lora_params())


def make_env(env_id, theta_vec=None):
    env = gym.make(env_id)
    if theta_vec is not None:
        set_multi_physics(env, env_id, list(zip(PARAM_NAMES, theta_vec)))
    return env

def eval_ppo(ppo, env_id, theta_vec, n_ep=20):
    env = make_env(env_id, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def eval_fn(fn, env_id, theta_vec, n_ep=20):
    env = make_env(env_id, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def collect_demos(ppo, env_id, theta_vec, n_ep):
    env = make_env(env_id, theta_vec); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close(); return np.array(ss), np.array(aa)

def train_adapt(model, S, A, T, n_epochs, lr=1e-3):
    """Train adaptation parameters (gates + LoRA) with frozen base."""
    params = model.adapt_params()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    n = len(S); bs = 512; best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=DEVICE)
        el = nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            pred = model(S[idx], T[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(model.state_dict()))
    if best[1]: model.load_state_dict(best[1])
    return best[0]

def finetune_lora(model, S, A, n_epochs=30, lr=5e-3):
    """Few-shot LoRA fine-tuning (no gates)."""
    params = model.lora_params()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    bs = min(256, len(S))
    for ep in range(n_epochs):
        idx = torch.randperm(len(S))
        for i in range(0, len(S), bs):
            batch = idx[i:i+bs]
            pred = model(S[batch])
            loss = F.mse_loss(pred, A[batch])
            opt.zero_grad(); loss.backward(); opt.step()

def calibrate_dr_cogate(model, S, A, T, n_epochs=30, lr=5e-3):
    """Few-shot calibration for DR+CoGATE."""
    fm = copy.deepcopy(model)
    params = fm.adapt_params()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    bs = min(256, len(S))
    best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(len(S), device=DEVICE)
        el = nb = 0
        for i in range(0, len(S), bs):
            idx = perm[i:i+bs]
            pred = fm(S[idx], T[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


def train_dr_large(env_id, train_thetas, total_steps):
    path = f"experts/{env_id}_DR_large_{total_steps//1000}k.zip"
    if os.path.exists(path):
        log(f"  Loading cached DR-Large from {path}")
        return PPO.load(path, device="cpu")
    log(f"  Training DR-Large ({total_steps//1000}k steps)...")
    def _mk():
        return DomainRandomizationEnv(env_id, train_thetas)
    venv = make_vec_env(_mk, n_envs=8)
    policy_kwargs = dict(net_arch=dict(pi=[256, 256, 256], vf=[256, 256, 256]), activation_fn=nn.Tanh)
    model = PPO("MlpPolicy", venv, verbose=0, device="cuda",
                policy_kwargs=policy_kwargs, learning_rate=3e-4, n_steps=2048,
                batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=total_steps)
    model.save(path); venv.close()
    return PPO.load(path, device="cpu")


def run_env(env_id):
    log(f"\n{'='*60}")
    log(f"  {env_id}")
    log(f"{'='*60}")

    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()
    steps = {"HalfCheetah-v4": 2_000_000, "Hopper-v4": 2_000_000,
             "Walker2d-v4": 2_000_000, "Ant-v4": 4_000_000}

    # Load or train DR-Large
    dr_ppo = train_dr_large(env_id, train_thetas, steps[env_id])

    # Load oracle experts and collect demos for Phase 2 training
    oracle_steps = {"HalfCheetah-v4": 1000, "Hopper-v4": 1000,
                    "Walker2d-v4": 1000, "Ant-v4": 2000}
    lo, hi = None, None
    RANK = 4

    # Collect training data from oracle experts
    log("  Collecting oracle demos for training...")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in tv)}_{oracle_steps[env_id]}k"
        oracle_path = os.path.join("experts", f"{tag}.zip")
        try:
            ppo = PPO.load(oracle_path, device="cpu")
        except:
            log(f"  WARN: missing oracle for {ts(tv)}, skip")
            continue
        ss, aa = collect_demos(ppo, env_id, tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        del ppo; gc.collect()

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std

    S_train = torch.FloatTensor(S_np).to(DEVICE)
    A_train = torch.FloatTensor(A_np).to(DEVICE)
    T_train = torch.FloatTensor(T_norm).to(DEVICE)
    log(f"  Training data: {len(S_np)} samples")
    del all_S, all_A, all_T, S_np, A_np, T_norm; gc.collect()

    # Train DR+CoGATE (Phase 2 only, DR base is frozen)
    log(f"  Training DR+CoGATE (r={RANK}, adapt only)...")
    set_seed(SEED)
    dr_cogate = DRCoGATE(dr_ppo, rank=RANK, d_theta=D_THETA).to(DEVICE)
    loss = train_adapt(dr_cogate, S_train, A_train, T_train, n_epochs=ADAPT_EPOCHS)
    log(f"  DR+CoGATE trained: loss={loss:.6f}, adapt_params={dr_cogate.n_adapt_params()}")

    # Evaluate on test configs
    R = {}
    for tv in test_thetas:
        tk = ts(tv)
        tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in tv)}_{oracle_steps[env_id]}k"
        oracle_path = os.path.join("experts", f"{tag}.zip")
        try:
            oracle_ppo = PPO.load(oracle_path, device="cpu")
        except:
            log(f"  WARN: missing oracle {tk}")
            continue

        if lo is None:
            env = make_env(env_id, tv)
            lo = env.action_space.low.copy(); hi = env.action_space.high.copy()
            env.close()

        # Oracle
        R.setdefault("Oracle", {})[tk] = eval_ppo(oracle_ppo, env_id, tv)

        # DR-zero
        R.setdefault("DR-zero", {})[tk] = eval_ppo(dr_ppo, env_id, tv)

        # DR+CoGATE zero-shot
        def mk_fn(m, tv_local):
            def fn(obs):
                with torch.no_grad():
                    s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
                    tn = [(tv_local[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
                    t = torch.FloatTensor([tn]).to(DEVICE)
                    return m(s, t).squeeze(0).cpu().numpy().clip(lo, hi)
            return fn
        R.setdefault("DR+CoGATE-zero", {})[tk] = eval_fn(mk_fn(dr_cogate, tv), env_id, tv)

        # Collect few-shot demos
        ss, aa = collect_demos(oracle_ppo, env_id, tv, n_ep=N_FS_DEMO)
        S_fs = torch.FloatTensor(ss).to(DEVICE)
        A_fs = torch.FloatTensor(aa).to(DEVICE)
        tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
        T_fs = torch.FloatTensor(np.tile(tn, (len(ss), 1))).to(DEVICE)

        # DR+CoGATE few-shot
        set_seed(SEED)
        fm = calibrate_dr_cogate(dr_cogate, S_fs, A_fs, T_fs, n_epochs=FS_EPOCHS, lr=FS_LR)
        R.setdefault("DR+CoGATE-fs", {})[tk] = eval_fn(mk_fn(fm, tv), env_id, tv)
        del fm; torch.cuda.empty_cache()

        # DR+LoRA few-shot (no gates, baseline)
        set_seed(SEED)
        dr_lora = DRLoRA(dr_ppo, rank=RANK*2).to(DEVICE)  # r=8 for fair param count
        finetune_lora(dr_lora, S_fs, A_fs, n_epochs=FS_EPOCHS, lr=FS_LR)
        def mk_fn_uncond(m):
            def fn(obs):
                with torch.no_grad():
                    s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
                    return m(s).squeeze(0).cpu().numpy().clip(lo, hi)
            return fn
        R.setdefault("DR+LoRA-fs", {})[tk] = eval_fn(mk_fn_uncond(dr_lora), env_id, tv)
        del dr_lora, S_fs, A_fs, T_fs, oracle_ppo; torch.cuda.empty_cache(); gc.collect()

        log(f"  {tk}: DR-z={R['DR-zero'][tk][0]:.0f} DR+CG-z={R['DR+CoGATE-zero'][tk][0]:.0f} "
            f"DR+CG-fs={R['DR+CoGATE-fs'][tk][0]:.0f} DR+LoRA-fs={R['DR+LoRA-fs'][tk][0]:.0f} "
            f"Oracle={R['Oracle'][tk][0]:.0f}")

    # Summary
    if "Oracle" in R:
        oracle_avg = np.mean([v[0] for v in R["Oracle"].values()])
        log(f"\n  {'Method':<22} {'Avg Ret':>10} {'%Oracle':>8}")
        log(f"  {'-'*42}")
        for method in ["Oracle", "DR-zero", "DR+CoGATE-zero", "DR+CoGATE-fs", "DR+LoRA-fs"]:
            if method in R:
                avg = np.mean([v[0] for v in R[method].values()])
                pct = avg / oracle_avg * 100
                log(f"  {method:<22} {avg:>10.0f} {pct:>7.1f}%")

    return R


def main():
    log("=" * 60)
    log("  DR + CoGATE: Factored gated LoRA on DR base")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    all_results = {}
    envs = sys.argv[1:] if len(sys.argv) > 1 else ["HalfCheetah-v4"]

    for env_id in envs:
        R = run_env(env_id)
        if R:
            all_results[env_id] = {
                m: {tk: {"mean": v[0], "std": v[1]} for tk, v in tv_dict.items()}
                for m, tv_dict in R.items()
            }

    with open("results/results_dr_cogate.json", "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    log(f"\nSaved to results/results_dr_cogate.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
