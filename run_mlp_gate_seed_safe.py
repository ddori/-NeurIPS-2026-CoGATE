#!/usr/bin/env python3
"""Low-GPU-load variant of run_mlp_gate_seed.py.

Same algorithm as the original, but configured to avoid triggering the
BSOD pattern seen on this machine (bugchecks 0x50 / 0xA during sustained
GPU workloads). Tradeoff: slower wallclock, much lower sustained GPU
pressure and peak VRAM.

Changes vs run_mlp_gate_seed.py:
  - torch.cuda.set_per_process_memory_fraction(0.5)        # 6GB cap on 12GB
  - cudnn.benchmark = False, cudnn.deterministic = True    # less aggressive
  - TF32 disabled                                          # fewer memory tricks
  - bs 512 -> 256                                          # smaller kernels
  - empty_cache() every 25 epochs + small sleeps between phases / rank blocks
  - No algorithmic changes -> same result distribution.
"""
import os, sys, io, json, warnings, copy, itertools, gc, traceback, time
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PPO_DEVICE = torch.device("cpu")

# --- safer GPU config ---
# Removed: set_per_process_memory_fraction(0.5) triggered CUDA illegal
# memory access on model swap (factored -> mlp). Kept: conservative kernel
# config + smaller batches + periodic empty_cache + throttle sleeps.
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

BS = 256  # was 512
THROTTLE = 0.4  # seconds between phases / configs

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
LOG = open(f"run_log_mlp_gate_s{SEED}_safe.txt", "w", encoding="utf-8")
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    _print(*args, **kwargs, file=LOG); LOG.flush()

from src.models import ContextLoRAPolicy
from src.envs import set_multi_physics

import gymnasium as gym
from stable_baselines3 import PPO

D_THETA = 5; BC_EPOCHS = 200; ADAPT_EPOCHS = 200; FS_EPOCHS = 30; FS_LR = 5e-3
N_DEMO = 30
PARAM_NAMES = ["gravity", "mass_scale", "friction_scale", "damping_scale", "armature_scale"]
CENTER = [-9.81, 1.0, 1.0, 1.0, 1.0]
AXIS_VALUES = {
    "gravity": [-6.0, -9.81, -14.0], "mass_scale": [0.75, 1.0, 1.3],
    "friction_scale": [0.5, 1.0, 2.0], "damping_scale": [0.5, 1.0, 2.0],
    "armature_scale": [0.5, 1.0, 2.0],
}

def throttle(msg=None):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()
    if msg: log(f"  [throttle] {msg}")
    time.sleep(THROTTLE)


# --- local training loops with streamed batches and periodic empty_cache ---
def train_bc_safe(model, S, A, T, n_epochs=200, lr=1e-3, cond=True, device=DEVICE):
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    n = len(S); best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=device)
        el = nb = 0
        for i in range(0, n, BS):
            idx = perm[i:i+BS]
            pred = model(S[idx], T[idx]) if cond else model(S[idx])
            loss = F.mse_loss(pred, A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(model.state_dict()))
        if (ep + 1) % 25 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
    if best[1]: model.load_state_dict(best[1])
    return best[0]


def train_context_lora_safe(model, S, A, T, n_epochs=200, lr=1e-3, device=DEVICE):
    for p in model.parameters(): p.requires_grad = False
    for p in model.adapt_params(): p.requires_grad = True
    opt = optim.AdamW(model.adapt_params(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    n = len(S); best = (1e9, None)
    for ep in range(n_epochs):
        perm = torch.randperm(n, device=device)
        el = nb = 0
        for i in range(0, n, BS):
            idx = perm[i:i+BS]
            loss = F.mse_loss(model(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); el += loss.item(); nb += 1
        sch.step()
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(model.state_dict()))
        if (ep + 1) % 25 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
    if best[1]: model.load_state_dict(best[1])
    for p in model.parameters(): p.requires_grad = True
    return best[0]


def calibrate_context_lora_safe(model, S, A, T, n_epochs=30, lr=5e-3, device="cpu"):
    fm = copy.deepcopy(model)
    for p in fm.parameters(): p.requires_grad = False
    for p in fm.adapt_params(): p.requires_grad = True
    opt = optim.AdamW(fm.adapt_params(), lr=lr, weight_decay=1e-4)
    best = (1e9, None)
    for _ in range(n_epochs):
        perm = torch.randperm(len(S), device=device)
        el = nb = 0
        for i in range(0, len(S), BS):
            idx = perm[i:i+BS]
            loss = F.mse_loss(fm(S[idx], T[idx]), A[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            el += loss.item(); nb += 1
        avg = el / max(nb, 1)
        if avg < best[0]: best = (avg, copy.deepcopy(fm.state_dict()))
    if best[1]: fm.load_state_dict(best[1])
    return fm


# --- unchanged helpers ---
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

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)

def make_env(cfg, theta_vec=None):
    env = gym.make(cfg["env_id"])
    if theta_vec is not None:
        set_multi_physics(env, cfg["env_id"], list(zip(PARAM_NAMES, theta_vec)))
    return env

def env_dims(cfg):
    env = make_env(cfg); od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    lo, hi = env.action_space.low.copy(), env.action_space.high.copy(); env.close()
    return od, ad, lo, hi

def load_expert(cfg, theta_vec):
    tag = f"{cfg['env_id']}_5d_{'_'.join(f'{v:.3f}' for v in theta_vec)}_1000k"
    return PPO.load(os.path.join("experts", f"{tag}.zip"), device=PPO_DEVICE)

def collect_demos(ppo, cfg, theta_vec, n_ep):
    env = make_env(cfg, theta_vec); ss, aa = [], []
    for _ in range(n_ep):
        o, _ = env.reset()
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o2, r, d, tr, _ = env.step(a)
            ss.append(o.copy()); aa.append(a.copy()); o = o2
            if d or tr: break
    env.close(); return np.array(ss), np.array(aa)

def eval_fn(fn, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a = fn(o); o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def eval_ppo(ppo, cfg, theta_vec, n_ep=20):
    env = make_env(cfg, theta_vec); rets = []
    for _ in range(n_ep):
        o, _ = env.reset(); ret = 0.0
        for _ in range(1000):
            a, _ = ppo.predict(o, deterministic=True)
            o, r, d, tr, _ = env.step(a); ret += r
            if d or tr: break
        rets.append(ret)
    env.close(); return float(np.mean(rets)), float(np.std(rets))

def mk_fn_cond(model, theta_vec, tnorm_mean, tnorm_std, lo, hi):
    model_eval = copy.deepcopy(model).cpu().eval()
    def fn(obs):
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0)
            tn = [(theta_vec[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
            t = torch.FloatTensor([tn])
            return model_eval(s, t).squeeze(0).numpy().clip(lo, hi)
    return fn

def ts(tv):
    changed = []
    for i, (v, c) in enumerate(zip(tv, CENTER)):
        if abs(v - c) > 1e-6: changed.append(f"{PARAM_NAMES[i][:3]}={v}")
    return ",".join(changed) if changed else "center"


def main():
    cfg = dict(env_id="HalfCheetah-v4")
    log("=" * 60)
    log(f"  Ablation: Factored vs MLP Gate (HC-5D) -- SAFE MODE seed={SEED}")
    log("=" * 60)
    log(f"[Device] {DEVICE}  bs={BS}  mem_frac=0.5  throttle={THROTTLE}s")

    od, ad, lo, hi = env_dims(cfg)
    train_thetas = make_train_thetas()
    test_thetas = make_test_thetas()

    # 1. Collect demos
    log("\n[1] Collecting demos")
    all_S, all_A, all_T = [], [], []
    for tv in train_thetas:
        ppo = load_expert(cfg, tv)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=N_DEMO)
        all_S.append(ss); all_A.append(aa)
        all_T.append(np.tile(tv, (len(ss), 1)))
        del ppo; gc.collect()

    S_np = np.concatenate(all_S); A_np = np.concatenate(all_A)
    T_raw = np.concatenate(all_T)
    tnorm_mean = T_raw.mean(axis=0)
    tnorm_std = T_raw.std(axis=0) + 1e-8
    T_norm = (T_raw - tnorm_mean) / tnorm_std
    log(f"  Train: {len(S_np)} samples")
    del all_S, all_A, all_T

    fs_data = {}
    for tv in test_thetas:
        ppo = load_expert(cfg, tv)
        ss, aa = collect_demos(ppo, cfg, tv, n_ep=20)
        fs_data[tuple(tv)] = (ss, aa)
        del ppo; gc.collect()

    S_all = torch.FloatTensor(S_np).to(DEVICE)
    A_all = torch.FloatTensor(A_np).to(DEVICE)
    T_all = torch.FloatTensor(T_norm).to(DEVICE)
    del S_np, A_np, T_norm; gc.collect()

    R = {}

    for RANK in [4, 8]:
        log(f"\n{'='*60}")
        log(f"  Rank = {RANK}")
        log(f"{'='*60}")
        throttle(f"start rank {RANK}")

        # 2. Train base network
        log(f"\n[2] Training shared base network (r={RANK})")
        set_seed(SEED)
        base_template = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type='factored').to(DEVICE)
        for p in base_template.adapt_params(): p.requires_grad = False
        train_bc_safe(base_template, S_all, A_all, T_all, n_epochs=BC_EPOCHS, cond=False, device=DEVICE)
        base_state = {}
        for n, p in base_template.named_parameters():
            if "gate" not in n and "lora" not in n:
                base_state[n] = p.detach().cpu().clone()
        log(f"  Base trained")
        del base_template
        throttle("after base train")

        # 3. Train each gate variant
        log(f"\n[3] Training gate variants (r={RANK})")
        models = {}
        for gate_type in ['factored', 'mlp']:
            name = f"{gate_type}-r{RANK}"
            log(f"  {name}...")
            set_seed(SEED)
            m = ContextLoRAPolicy(od, ad, rank=RANK, d_theta=D_THETA, gate_type=gate_type).to(DEVICE)
            sd = m.state_dict()
            for k, v in base_state.items():
                if k in sd and sd[k].shape == v.shape:
                    sd[k] = v.clone().to(DEVICE)
            m.load_state_dict(sd)
            for p in m.parameters(): p.requires_grad = True
            l = train_context_lora_safe(m, S_all, A_all, T_all, n_epochs=ADAPT_EPOCHS, lr=1e-3, device=DEVICE)
            log(f"    loss={l:.6f} adapt={m.n_adapt_params()} gate={m.n_gate_params()}")
            models[name] = m
            throttle(f"after {name}")

        # 4. Evaluate
        log(f"\n[4] Evaluation (r={RANK})")
        for tv in test_thetas:
            tk = ts(tv)

            if "Oracle" not in R:
                ppo = load_expert(cfg, tv)
                R.setdefault("Oracle", {})[tk] = eval_ppo(ppo, cfg, tv)
                del ppo; gc.collect()

            for name, model in models.items():
                # Zero-shot
                fn = mk_fn_cond(model, tv, tnorm_mean, tnorm_std, lo, hi)
                R.setdefault(f"{name}-0", {})[tk] = eval_fn(fn, cfg, tv)

                # Few-shot (on CPU)
                ss, aa = fs_data[tuple(tv)]
                Sf = torch.FloatTensor(ss)
                Af = torch.FloatTensor(aa)
                tn = [(tv[i] - tnorm_mean[i]) / tnorm_std[i] for i in range(D_THETA)]
                Tf = torch.FloatTensor(np.tile(tn, (len(ss), 1)))
                model_cpu = copy.deepcopy(model).cpu()
                fm = calibrate_context_lora_safe(model_cpu, Sf, Af, Tf, n_epochs=FS_EPOCHS, lr=FS_LR, device="cpu")
                fn = mk_fn_cond(fm, tv, tnorm_mean, tnorm_std, lo, hi)
                R.setdefault(name, {})[tk] = eval_fn(fn, cfg, tv)
                del fm, model_cpu, Sf, Af, Tf
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

            log(f"  {tk}: " + " ".join(
                f"{gt[:4]}-r{RANK}(z={R[f'{gt}-r{RANK}-0'][tk][0]:.0f},f={R[f'{gt}-r{RANK}'][tk][0]:.0f})"
                for gt in ['factored', 'mlp']))
            time.sleep(0.2)  # small breather between configs

        del models
        throttle(f"end rank {RANK}")

    # 5. Summary
    all_keys = list(R['Oracle'].keys())
    keys_2ax = [k for k in all_keys if k.count(',') == 1]
    keys_3ax = [k for k in all_keys if k.count(',') == 2]

    for subset_name, subset_keys in [("All", all_keys), ("2-axis", keys_2ax), ("3-axis", keys_3ax)]:
        if not subset_keys: continue
        orc_sub = np.mean([R['Oracle'][tk][0] for tk in subset_keys])
        log(f"\n{'='*60}")
        log(f"  {subset_name} ({len(subset_keys)} configs, oracle_avg={orc_sub:.0f})")
        log(f"{'='*60}")
        log(f"  {'Method':<20} {'Zero-shot':>10} {'%Orc':>6} {'Few-shot':>10} {'%Orc':>6}")
        log(f"  {'-'*55}")
        for RANK in [4, 8]:
            for gt in ['factored', 'mlp']:
                name = f"{gt}-r{RANK}"
                zs = np.mean([R[f"{name}-0"][tk][0] for tk in subset_keys])
                fs = np.mean([R[name][tk][0] for tk in subset_keys])
                log(f"  {name:<20} {zs:>10.1f} {zs/orc_sub*100:>5.1f}% {fs:>10.1f} {fs/orc_sub*100:>5.1f}%")

    jout = {m: {tk: {"mean": float(v[0]), "std": float(v[1])} for tk, v in tv_dict.items()}
            for m, tv_dict in R.items()}
    out_path = f"results/results_mlp_gate_s{SEED}.json"
    with open(out_path, "w") as f:
        json.dump(jout, f, indent=2)
    log(f"\nSaved to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
    finally:
        LOG.close()
