#!/usr/bin/env python3
"""Retry wrapper for run_d7_seed.py. Re-launches the child process on
non-zero exit (CUDA illegal memory access, OOM, etc.) up to N times.
Each retry spawns a fresh Python interpreter, so no lingering CUDA state.

Usage: python run_d7_retry.py <SEED> [max_retries=3]
"""
import subprocess, sys, os, time

SEED = sys.argv[1] if len(sys.argv) > 1 else "123"
MAX_RETRIES = int(sys.argv[2]) if len(sys.argv) > 2 else 3

env = os.environ.copy()
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

for attempt in range(1, MAX_RETRIES + 1):
    print(f"[retry-wrapper] Attempt {attempt}/{MAX_RETRIES} for SEED={SEED}", flush=True)
    result = subprocess.run(
        [sys.executable, "run_d7_seed.py", SEED],
        env=env,
    )
    if result.returncode == 0:
        print(f"[retry-wrapper] SEED={SEED} succeeded on attempt {attempt}", flush=True)
        break
    print(f"[retry-wrapper] SEED={SEED} failed (exit {result.returncode}), "
          f"cooldown 15s then retry", flush=True)
    time.sleep(15)
else:
    print(f"[retry-wrapper] SEED={SEED} failed after {MAX_RETRIES} attempts", flush=True)
    sys.exit(1)
