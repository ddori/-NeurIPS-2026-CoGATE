#!/usr/bin/env python3
"""Aggregate MLP-gate vs factored-linear ablation across BC seeds.

Uses the 13-config per-config oracle from results_multiseed.json
(shared cached PPO experts) as the %oracle denominator.
"""
import json, os, numpy as np
from glob import glob

SEEDS = [42, 123, 456]
METHODS = ["factored-r4-0", "factored-r4", "mlp-r4-0", "mlp-r4",
           "factored-r8-0", "factored-r8", "mlp-r8-0", "mlp-r8"]


def load_oracle():
    d = json.load(open("results/results_multiseed.json"))
    return {k: v["mean"] for k, v in d["oracle"].items()}


def per_config(d, method, oracle, axes=None):
    keys = [k for k in d.get(method, {}) if axes is None or k.count(",") + 1 == axes]
    return [100.0 * d[method][k]["mean"] / oracle[k] for k in sorted(keys) if k in oracle]


def sum_ratio(d, method, oracle, axes=None):
    """Total-return / total-oracle normalization (matches paper tab:mlp_gate)."""
    keys = [k for k in d.get(method, {}) if (axes is None or k.count(",") + 1 == axes) and k in oracle]
    if not keys: return float("nan")
    tm = sum(d[method][k]["mean"] for k in keys)
    to = sum(oracle[k] for k in keys)
    return 100.0 * tm / to


def fmt(xs):
    xs = np.array(xs)
    return f"{xs.mean():6.1f}+-{xs.std():.1f}"


def main():
    oracle = load_oracle()
    print("Oracle has", len(oracle), "configs")

    results = {}
    for s in SEEDS:
        p = f"results/results_mlp_gate_s{s}.json"
        if not os.path.exists(p):
            print(f"  missing seed {s}")
            continue
        results[s] = json.load(open(p))

    seeds_avail = list(results.keys())
    print(f"Seeds loaded: {seeds_avail} (n={len(seeds_avail)})")

    # Aggregate: SUM/SUM %oracle per method per seed (matches paper tab:mlp_gate);
    # then report mean+-std across seeds.
    print("\n" + "=" * 76)
    print(f"  MLP-gate ablation (sum/sum %oracle), n={len(seeds_avail)} seeds, 13 configs")
    print("=" * 76)
    header = f"{'method':20s}  {'all':>14s}  {'2-ax':>14s}  {'3-ax':>14s}"
    print(header)
    agg = {}
    for m in METHODS:
        all_s = [sum_ratio(results[s], m, oracle) for s in seeds_avail]
        a2    = [sum_ratio(results[s], m, oracle, 2) for s in seeds_avail]
        a3    = [sum_ratio(results[s], m, oracle, 3) for s in seeds_avail]
        print(f"{m:20s}  {fmt(all_s):>14s}  {fmt(a2):>14s}  {fmt(a3):>14s}")
        agg[m] = {"all": (float(np.mean(all_s)), float(np.std(all_s))),
                  "2ax": (float(np.mean(a2)),   float(np.std(a2))),
                  "3ax": (float(np.mean(a3)),   float(np.std(a3)))}

    # Paired MLP vs factored (per-config, per-seed)
    print("\n" + "=" * 76)
    print("  Paired MLP - factored (per-config %oracle, matched by seed+config)")
    print("=" * 76)
    try:
        from scipy import stats as st
    except Exception:
        st = None

    for rank in [4, 8]:
        for phase_tag, phase in [("zero", "-0"), ("few", "")]:
            f_name = f"factored-r{rank}{phase}"
            m_name = f"mlp-r{rank}{phase}"
            for tag, ax in [("all", None), ("2ax", 2), ("3ax", 3)]:
                f_vals, m_vals = [], []
                for s in seeds_avail:
                    f_vals += per_config(results[s], f_name, oracle, ax)
                    m_vals += per_config(results[s], m_name, oracle, ax)
                f_vals, m_vals = np.array(f_vals), np.array(m_vals)
                if len(f_vals) == 0:
                    continue
                diff = m_vals - f_vals
                rng = np.random.default_rng(0)
                boots = [rng.choice(diff, len(diff), replace=True).mean()
                         for _ in range(10000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                if st is not None and len(diff) > 1:
                    t, p = st.ttest_rel(m_vals, f_vals)
                    tp = f"t={t:+.2f} p={p:.3g}"
                else:
                    tp = ""
                print(f"  r={rank} {phase_tag:4s} [{tag:3s}]  n={len(diff):3d}  "
                      f"fact={f_vals.mean():6.1f}  mlp={m_vals.mean():6.1f}  "
                      f"diff={diff.mean():+6.1f}pp  "
                      f"95%CI=[{lo:+5.1f},{hi:+5.1f}]  {tp}")

    # Per-seed wins (method-wise) for the paper
    print("\n" + "=" * 76)
    print("  Wins (mlp > factored), per-config counts summed across seeds")
    print("=" * 76)
    for rank in [4, 8]:
        for phase_tag, phase in [("zero", "-0"), ("few", "")]:
            f_name = f"factored-r{rank}{phase}"
            m_name = f"mlp-r{rank}{phase}"
            f_vals, m_vals = [], []
            for s in seeds_avail:
                f_vals += per_config(results[s], f_name, oracle)
                m_vals += per_config(results[s], m_name, oracle)
            if not f_vals:
                continue
            f_arr, m_arr = np.array(f_vals), np.array(m_vals)
            wins = int(np.sum(m_arr > f_arr))
            print(f"  r={rank} {phase_tag:4s}  n={len(f_arr)}  MLP_wins={wins}/{len(f_arr)} ({100*wins/len(f_arr):.0f}%)")

    with open("results/mlp_gate_summary.json", "w") as f:
        json.dump({"seeds": seeds_avail, "agg": agg}, f, indent=2)
    print("\nSaved -> results/mlp_gate_summary.json")


if __name__ == "__main__":
    main()
