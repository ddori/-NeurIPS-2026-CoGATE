#!/usr/bin/env python3
"""Re-run only the failing TIC environments with fixed configs."""
import os, sys, time, json, warnings, copy, traceback
import io
import numpy as np
import torch

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG = open("run_log_fix.txt", "w", encoding="utf-8", buffering=1)
_print = print
def log(*args, **kwargs):
    kwargs.pop("flush", None)
    _print(*args, **kwargs, flush=True)
    kwargs["file"] = LOG
    _print(*args, **kwargs)
    LOG.flush()

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("experts", exist_ok=True)

from src.configs import ENV_CONFIGS
from src.envs import env_dims, train_expert, eval_ppo, collect_demos
from src.models import FiLMPolicy, ConcatPolicy, PlainPolicy, HyperNetPolicy
from src.training import train_bc, train_film_twophase, calibrate_env_module
from src.analysis import tic_check, affine_analysis

log(f"[Device] {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

# Import the run function from run_quick
from run_quick import mk_fn, eval_policy_fn, run_env_quick

# Only re-run the failing environments
FIX_ENVS = ["Walker2d-Gravity", "Pendulum-Gravity"]

log("=" * 60)
log("  TIC Fix Run - Walker2d + Pendulum (updated configs)")
log("=" * 60)
t0 = time.time()

results = {}
for ek in FIX_ENVS:
    cfg = ENV_CONFIGS[ek]
    try:
        results[ek] = run_env_quick(ek, cfg)
    except Exception as e:
        log(f"\n  ERROR {ek}: {e}")
        log(traceback.format_exc())

elapsed = time.time() - t0
log(f"\n{'='*60}")
log(f"  DONE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
log(f"{'='*60}")

# Summary
log(f"\n  === FIX RESULTS ===")
for ek, res in results.items():
    R = res["methods"]
    tvs = ENV_CONFIGS[ek]["test_thetas"]
    fc = np.mean([R["FiLM+Cal"][v][0] for v in tvs if v in R.get("FiLM+Cal",{})])
    zs = np.mean([R["ZeroShot"][v][0] for v in tvs if v in R.get("ZeroShot",{})])
    ct = np.mean([R["Concat-theta"][v][0] for v in tvs if v in R.get("Concat-theta",{})])
    orc = np.mean([R["Oracle-PPO"][v][0] for v in tvs if v in R.get("Oracle-PPO",{})])
    win = "PASS" if (fc > zs and fc > ct) else "FAIL"
    log(f"  {ek}: FiLM+Cal={fc:.0f} ZS={zs:.0f} Concat={ct:.0f} Oracle={orc:.0f} [{win}]")

LOG.flush(); LOG.close()
