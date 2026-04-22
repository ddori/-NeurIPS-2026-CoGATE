#!/usr/bin/env python3
"""Aggregate Humanoid multi-seed results across r=8/16/32.

Result file format (per seed/rank):
  {cfg_key: {Oracle, CoGATE-0, CoGATE-FS, Concat-0, Concat-FS} : {mean, std}}
"""
import json, os, numpy as np, glob

SEEDS_R = {8: [42, 123, 456, 789, 2024],
           16: [42, 123, 456, 789, 2024],
           32: [42, 123, 456]}

METHODS = ["CoGATE-0", "Concat-0", "CoGATE-FS", "Concat-FS"]


def axes(k): return len(k.split(","))


def total_ratio(d, method, ax=None):
    keys = [k for k in d if ax is None or axes(k) == ax]
    orc = sum(d[k]["Oracle"]["mean"] for k in keys)
    m = sum(d[k][method]["mean"] for k in keys)
    return 100.0 * m / max(orc, 1.0)


def per_config(d, method, ax=None):
    keys = sorted(k for k in d if ax is None or axes(k) == ax)
    return [100.0 * d[k][method]["mean"] / max(d[k]["Oracle"]["mean"], 1.0)
            for k in keys]


def fmt(xs):
    xs = np.array(xs)
    return f"{xs.mean():5.1f}±{xs.std():.1f}"


def load(seed, rank):
    p = f"results/results_humanoid_ms_s{seed}_r{rank}.json"
    if not os.path.exists(p): return None
    return json.load(open(p))


def main():
    print("=" * 78)
    print("  Humanoid multi-seed aggregate (mean±std across seeds)")
    print("=" * 78)

    summary = {}
    for rank, seeds in SEEDS_R.items():
        dlist = [(s, load(s, rank)) for s in seeds]
        dlist = [(s, d) for s, d in dlist if d is not None]
        seeds_avail = [s for s, _ in dlist]
        print(f"\n-- rank={rank}  seeds={seeds_avail} (n={len(dlist)}) --")
        print(f"{'method':12s}  {'all':>12s}  {'2-ax':>12s}  {'3-ax':>12s}")
        rk = {}
        for m in METHODS:
            all_s = [total_ratio(d, m) for _, d in dlist]
            a2 = [total_ratio(d, m, 2) for _, d in dlist]
            a3 = [total_ratio(d, m, 3) for _, d in dlist]
            print(f"{m:12s}  {fmt(all_s):>12s}  {fmt(a2):>12s}  {fmt(a3):>12s}")
            rk[m] = {"all": (float(np.mean(all_s)), float(np.std(all_s))),
                     "2ax": (float(np.mean(a2)),   float(np.std(a2))),
                     "3ax": (float(np.mean(a3)),   float(np.std(a3))),
                     "seeds": seeds_avail}
        summary[f"r={rank}"] = rk

    # Paired CoGATE vs Concat within each rank
    print("\n" + "=" * 78)
    print("  Paired CoGATE - Concat (per-config %oracle, matched by seed+config)")
    print("=" * 78)
    try:
        from scipy import stats as st
    except Exception:
        st = None

    for rank, seeds in SEEDS_R.items():
        dlist = [load(s, rank) for s in seeds if load(s, rank) is not None]
        if not dlist: continue
        print(f"\n-- rank={rank}  n_seeds={len(dlist)} --")
        for phase in ["0", "FS"]:
            for tag, ax in [("all", None), ("2ax", 2), ("3ax", 3)]:
                cg, cc = [], []
                for d in dlist:
                    cg += per_config(d, f"CoGATE-{phase}", ax)
                    cc += per_config(d, f"Concat-{phase}", ax)
                cg, cc = np.array(cg), np.array(cc)
                diff = cg - cc
                rng = np.random.default_rng(0)
                boots = [rng.choice(diff, len(diff), replace=True).mean()
                         for _ in range(10000)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                if st is not None and len(diff) > 1:
                    t, p = st.ttest_rel(cg, cc); tp = f"t={t:+.2f} p={p:.3g}"
                else:
                    tp = ""
                print(f"  {phase:4s} [{tag:3s}]  n={len(diff):3d}  "
                      f"CG={cg.mean():5.1f}  Cc={cc.mean():5.1f}  "
                      f"diff={diff.mean():+5.1f}pp  "
                      f"95%CI=[{lo:+5.1f},{hi:+5.1f}]  {tp}")

    with open("results/humanoid_ms_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved → results/humanoid_ms_summary.json")


if __name__ == "__main__":
    main()
