#!/usr/bin/env python3
"""
DR with matched architecture (3-layer, 256 hidden) for fair comparison.

Addresses reviewer concern: DR's SB3 default (2-layer, 64 hidden, 5.7K params)
may be too small for fair few-shot comparison with CoGATE (3-layer, 256 hidden, 137K params).

Trains DR with same-sized policy, then applies LoRA / Full-FT few-shot.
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

LOG = open("run_log_dr_large.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from src.envs import set_multi_physics

D_THETA = 5; SEED = 42
FS_EPOCHS = 30; FS_LR = 5e-3; N_FS_DEMO = 20
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

ENV_PPO_STEPS = {
    "HalfCheetah-v4": 2_000_000,
    "Hopper-v4": 2_000_000,
    "Walker2d-v4": 2_000_000,
    "Ant-v4": 4_000_000,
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


def train_dr_large(env_id, train_thetas, total_steps):
    """Train DR with 3-layer 256-hidden architecture matching CoGATE."""
    path = f"experts/{env_id}_DR_large_{total_steps//1000}k.zip"
    if os.path.exists(path):
        log(f"  Loading cached large DR policy from {path}")
        return PPO.load(path, device="cpu")

    log(f"  Training large DR policy ({total_steps//1000}k steps)...")

    def _mk():
        return DomainRandomizationEnv(env_id, train_thetas)

    venv = make_vec_env(_mk, n_envs=8)

    # Match CoGATE architecture: 3 layers, 256 hidden
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256, 256], vf=[256, 256, 256]),
        activation_fn=nn.Tanh,
    )

    model = PPO("MlpPolicy", venv, verbose=0, device="cuda",
                policy_kwargs=policy_kwargs,
                learning_rate=3e-4, n_steps=2048, batch_size=256,
                n_epochs=10, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005)
    model.learn(total_timesteps=total_steps)
    model.save(path)
    venv.close()

    # Count params
    loaded = PPO.load(path, device="cpu")
    actor_params = sum(p.numel() for n, p in loaded.policy.named_parameters()
                       if "mlp_extractor.policy_net" in n or "action_net" in n)
    log(f"  Large DR policy saved: {actor_params} actor params")
    return loaded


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
    env.close()
    return float(np.mean(rets)), float(np.std(rets))


def eval_policy_fn(fn, env_id, theta_vec, n_ep=20):
    env = make_env(env_id, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close()
    return float(np.mean(rets)), float(np.std(rets))


def collect_demos(ppo, env_id, theta_vec, n_ep):
    env = make_env(env_id, theta_vec)
    ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close()
    return np.array(ss), np.array(aa)


# === LoRA for large DR ===

class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=4):
        super().__init__()
        d_in = base_linear.in_features
        d_out = base_linear.out_features
        self.base_weight = nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
        self.base_bias = nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(d_in, rank) / (d_in ** 0.5))
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))

    def forward(self, x):
        return F.linear(x, self.base_weight, self.base_bias) + x @ self.lora_A @ self.lora_B


class DRLargeWithLoRA(nn.Module):
    def __init__(self, ppo_model, rank=8):
        super().__init__()
        policy = ppo_model.policy
        layers = list(policy.mlp_extractor.policy_net.children())
        self.layers = nn.ModuleList()
        self.activations = []
        for layer in layers:
            if isinstance(layer, nn.Linear):
                self.layers.append(LoRALinear(layer, rank))
                self.activations.append(False)
            else:
                self.activations.append(True)
                self.layers.append(layer)
        self.action_lora = LoRALinear(policy.action_net, rank)

    def forward(self, s):
        x = s
        for layer, is_act in zip(self.layers, self.activations):
            x = layer(x)
        return self.action_lora(x)

    def lora_params(self):
        params = []
        for layer in self.layers:
            if isinstance(layer, LoRALinear):
                params.extend([layer.lora_A, layer.lora_B])
        params.extend([self.action_lora.lora_A, self.action_lora.lora_B])
        return params

    def n_lora_params(self):
        return sum(p.numel() for p in self.lora_params())


class DRLargeFullFT(nn.Module):
    def __init__(self, ppo_model):
        super().__init__()
        policy = ppo_model.policy
        self.policy_net = copy.deepcopy(policy.mlp_extractor.policy_net)
        self.action_net = copy.deepcopy(policy.action_net)

    def forward(self, s):
        return self.action_net(self.policy_net(s))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def finetune_model(model, S, A, params_to_tune, n_epochs=30, lr=5e-3):
    opt = torch.optim.AdamW(params_to_tune, lr=lr, weight_decay=1e-4)
    bs = min(256, len(S))
    for ep in range(n_epochs):
        idx = torch.randperm(len(S))
        for i in range(0, len(S), bs):
            batch = idx[i:i+bs]
            pred = model(S[batch])
            loss = F.mse_loss(pred, A[batch])
            opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def run_env(env_id):
    log(f"\n{'='*60}")
    log(f"  {env_id}")
    log(f"{'='*60}")

    train_thetas = make_train_thetas()
    total_steps = ENV_PPO_STEPS[env_id]

    # Train large DR policy
    dr_ppo = train_dr_large(env_id, train_thetas, total_steps)
    test_thetas = make_test_thetas()

    # Oracle experts
    oracle_steps = {"HalfCheetah-v4": 1000, "Hopper-v4": 1000,
                    "Walker2d-v4": 1000, "Ant-v4": 2000}

    R = {}
    lo, hi = None, None

    for tv in test_thetas:
        tk = ts(tv)

        tag = f"{env_id}_5d_{'_'.join(f'{v:.3f}' for v in tv)}_{oracle_steps[env_id]}k"
        oracle_path = os.path.join("experts", f"{tag}.zip")
        try:
            oracle_ppo = PPO.load(oracle_path, device="cpu")
        except Exception as e:
            log(f"  WARN: Oracle {tk}: {e}")
            continue

        if lo is None:
            env = make_env(env_id, tv)
            lo = env.action_space.low.copy()
            hi = env.action_space.high.copy()
            env.close()

        R.setdefault("Oracle", {})[tk] = eval_ppo(oracle_ppo, env_id, tv)
        R.setdefault("DR-L-zero", {})[tk] = eval_ppo(dr_ppo, env_id, tv)

        # Collect demos
        ss, aa = collect_demos(oracle_ppo, env_id, tv, n_ep=N_FS_DEMO)
        S = torch.FloatTensor(ss).to(DEVICE)
        A = torch.FloatTensor(aa).to(DEVICE)
        del oracle_ppo; gc.collect()

        # DR-Large + LoRA r8
        set_seed(SEED)
        model = DRLargeWithLoRA(dr_ppo, rank=8).to(DEVICE)
        lora_p = model.lora_params()
        finetune_model(model, S, A, lora_p, n_epochs=FS_EPOCHS, lr=FS_LR)
        def mk_fn(m):
            def fn(obs):
                with torch.no_grad():
                    s = torch.FloatTensor(obs).unsqueeze(0).to(DEVICE)
                    return m(s).squeeze(0).cpu().numpy().clip(lo, hi)
            return fn
        ret = eval_policy_fn(mk_fn(model), env_id, tv)
        R.setdefault("DR-L+LoRA-r8", {})[tk] = ret
        n_lp = model.n_lora_params()
        log(f"  {tk}: LoRA-r8({n_lp}p)={ret[0]:.0f} ", end="")
        del model; torch.cuda.empty_cache()

        # DR-Large + Full-FT
        set_seed(SEED)
        model_ft = DRLargeFullFT(dr_ppo).to(DEVICE)
        finetune_model(model_ft, S, A, list(model_ft.parameters()),
                       n_epochs=FS_EPOCHS, lr=FS_LR)
        ret_ft = eval_policy_fn(mk_fn(model_ft), env_id, tv)
        R.setdefault("DR-L+Full-FT", {})[tk] = ret_ft
        log(f"FT({model_ft.n_params()}p)={ret_ft[0]:.0f} Oracle={R['Oracle'][tk][0]:.0f}")
        del model_ft, S, A; torch.cuda.empty_cache(); gc.collect()

    # Summary
    if "Oracle" in R:
        oracle_avg = np.mean([v[0] for v in R["Oracle"].values()])
        log(f"\n  {'Method':<20} {'Avg Ret':>10} {'%Oracle':>8}")
        log(f"  {'-'*40}")
        for method in ["Oracle", "DR-L-zero", "DR-L+LoRA-r8", "DR-L+Full-FT"]:
            if method in R:
                avg = np.mean([v[0] for v in R[method].values()])
                pct = avg / oracle_avg * 100
                log(f"  {method:<20} {avg:>10.0f} {pct:>7.1f}%")

    return R


def main():
    log("=" * 60)
    log("  DR Large Architecture (3-layer 256-hidden)")
    log("=" * 60)
    log(f"[Device] {DEVICE}")

    all_results = {}
    envs = sys.argv[1:] if len(sys.argv) > 1 else ["HalfCheetah-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4"]

    for env_id in envs:
        R = run_env(env_id)
        if R:
            all_results[env_id] = {
                m: {tk: {"mean": v[0], "std": v[1]} for tk, v in tv_dict.items()}
                for m, tv_dict in R.items()
            }

    with open("results/results_dr_large.json", "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    log(f"\nSaved to results/results_dr_large.json")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
